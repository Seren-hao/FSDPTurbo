# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Iterable, Iterator
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING
import weakref
import torch

from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import (
    expert_fully_shard_modules,
)
from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
    fully_shard_parallel_modules,
)
from fsdp_turbo.distributed.parallel_state import init_parallel_state
from fsdp_turbo.distributed.tensor_parallel.tensor_parallel import (
    tensor_parallel_modules,
)
from fsdp_turbo.memory.chunk_batch.chunk_batch import chunk_batch_modules
from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_context_parallel import (
    ulysses_context_parallelize_modules,
)
from fsdp_turbo.distributed.context_parallel.kv_allgather.kv_allgather_context_parallel import (
    kv_allgather_context_parallelize_modules,
)
from fsdp_turbo.distributed.context_parallel.kcp.kcp_context_parallel import (
    kcp_context_parallelize_modules,
)
from fsdp_turbo.distributed.context_parallel.patch import apply_cp_loss_patches
from fsdp_turbo.memory.recompute.recompute import (
    RecomputePlanConfig,
    _replay_context,
    recompute_modules,
    register_replay_context,
    unregister_replay_context,
)
from fsdp_turbo.memory.swap.swap_manager import SwapManager
from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, uses_hybrid_cp_zigzag_layout
from fsdp_turbo.distributed.expert_parallel.expert_parallel import (
    expert_parallelize_modules,
    get_ep_modules,
)
from fsdp_turbo.rl_accelerate.router_replay import (
    RouterReplayController,
    router_replay_modules,
)
from fsdp_turbo.distributed.vocab_parallel.vocab_parallel import (
    vocab_parallelize_modules,
)
from fsdp_turbo.distributed.vocab_parallel.vocab_fully_shard_parallel import (
    vocab_fully_shard_modules,
)
from fsdp_turbo.utils.patch import apply_module_patches

if TYPE_CHECKING:
    from fsdp_turbo.memory.recompute.recompute import CheckpointInputContextFactory
    from fsdp_turbo.memory.unified_activation_memory import UnifiedActivationManager


class FSDPTurbo(torch.nn.Module):
    """Apply configured model parallelism, memory policies and quantization."""

    def __init__(self, config: FSDPTurboConfig, model: torch.nn.Module):
        super().__init__()
        self.config = config
        self.model = model
        self.swap_manager: SwapManager | None = None
        self.uam: UnifiedActivationManager | None = None
        self.router_replay_controller: RouterReplayController | None = None

        self.parallel_state = init_parallel_state(self.config)
        self.apply_quantization_modules()
        self.apply_tp_modules()
        self._capture_tp_info_on_mx_linear()
        self.apply_cp_modules()
        self.apply_module_patches()
        self.apply_ep_modules()
        self.apply_vp_modules()
        self.apply_router_replay_modules()
        self.apply_pre_fsdp_module_hooks()
        self.apply_recompute_modules()
        self.apply_swap_activation_modules()
        self.apply_chunk_batch_modules()
        self.apply_fsdp_modules()
        self.apply_uam_modules()

    def apply_uam_modules(self) -> None:
        """Build the UAM runtime for ``memory.uam`` when enabled."""
        if not self.config.memory.uam:
            self.uam = None
            return
        from fsdp_turbo.memory.unified_activation_memory import (
            UnifiedActivationConfig,
            UnifiedActivationManager,
        )
        from fsdp_turbo.utils.str_match import module_name_match

        uam_plan = self.config.memory.uam_plan
        runtime_config = UnifiedActivationConfig.from_policy_mapping(uam_plan)
        distributed = self.config.distributed
        collective_modules = (
            get_ep_modules(self.model, distributed.ep_plan) if distributed.expert_parallel_size > 1 else ()
        )
        self.uam = UnifiedActivationManager(
            runtime_config,
            matcher=module_name_match,
            recompute_context=_replay_context,
        )
        self.uam.register_model(self.model, collective_modules=collective_modules)

    def apply_fsdp_modules(self):
        # Use 2D (dp, fsdp) mesh so FSDP2 treats dense params as HSDP and
        # all-reduces gradients across the dp (replicate) dim.  Using the 1D
        # fsdp mesh skips the dp all-reduce, yielding wrong gradients when the
        # fsdp domain is not filled (data_parallel_size > 1).
        self.model = fully_shard_parallel_modules(
            self.model,
            self.parallel_state.get_device_mesh("dp_fsdp"),
            self.config.distributed.fsdp_plan,
            self.config.distributed.ep_plan,
        )

    def apply_pre_fsdp_module_hooks(self):
        """Allow modules with nonstandard storage to prepare before FSDP."""
        ignored_modules = self.config.distributed.fsdp_plan.ignored_modules
        for name, module in self.model.named_modules():
            prepare = getattr(module, "pre_fsdp_hook", None)
            if not callable(prepare):
                continue
            prepare(self.parallel_state)
            if name not in ignored_modules:
                ignored_modules.append(name)

    def apply_tp_modules(self):
        if self.config.distributed.tensor_parallel_size == 1:
            return
        self.model = tensor_parallel_modules(
            self.model,
            self.parallel_state.get_tp_device_mesh(),
            self.config.distributed.tp_plan,
        )

    def apply_cp_modules(self) -> None:
        """Configure native CP, 2D KDA/MLA adapters or legacy attention/loss wrappers."""
        cp_plan = self.config.distributed.cp_plan
        if cp_plan.kda_backend == "hybrid_p2p":
            from fsdp_turbo.distributed.context_parallel.hybrid_cp import HybridCPRuntime, bind_hybrid_cp

            runtime = HybridCPRuntime(
                self.parallel_state.get_cp_group(),
                self.parallel_state.get_ulysses_group(),
                self.parallel_state.get_kda_p2p_group() if self.config.distributed.kda_p2p_parallel_size > 1 else None,
            )
            bind_hybrid_cp(self.model, runtime, required_roles=("kda",))
            if self.parallel_state.get_cp_group_size() > 1:
                apply_cp_loss_patches(
                    cp_plan.loss_function_patches,
                    runtime.cp_group,
                    zigzag=uses_hybrid_cp_zigzag_layout(cp_plan),
                )
            return
        ulysses_enabled = self.config.distributed.ulysses_parallel_size > 1
        kcp_enabled = self.config.distributed.kcp_parallel_size > 1
        cp_enabled = self.parallel_state.get_cp_group_size() > 1
        if cp_plan.tnd_enabled or self.parallel_state.get_kvallgather_group_size() > 1:
            self.model = kv_allgather_context_parallelize_modules(
                self.model,
                self.parallel_state.get_kvallgather_group(),
                cp_plan,
            )

        if not kcp_enabled and (ulysses_enabled or (cp_enabled and cp_plan.ulysses_function_patches)):
            self.model = ulysses_context_parallelize_modules(
                self.model,
                self.parallel_state.get_ulysses_group(),
                cp_plan,
            )

        if kcp_enabled:
            self.model = kcp_context_parallelize_modules(
                self.model,
                self.parallel_state.get_cp_group(),
                cp_plan,
                kcp_state_group=self.parallel_state.get_kcp_state_group(),
                ulysses_group=self.parallel_state.get_ulysses_group(),
            )

        # Attention wrappers compose on their own axes. A causal-LM loss must
        # instead see the complete context-parallel domain and is installed once.
        if self.parallel_state.get_cp_group_size() > 1 and cp_plan.loss_function_patches:
            apply_cp_loss_patches(
                cp_plan.loss_function_patches,
                self.parallel_state.get_cp_group(),
                balanced_kv=cp_plan.kv_allgather_native and self.parallel_state.get_kvallgather_group_size() > 1,
            )

    def apply_ep_modules(self) -> None:
        """Install EP and pass quantization metadata to its framework-owned setup."""
        if self.config.distributed.expert_parallel_size > 1:
            plan = self.config.distributed.ep_plan
            if plan.dispatcher == "moonep":
                from fsdp_turbo.distributed.expert_parallel.moonep.plan import fill_moonep_static_shape

                fill_moonep_static_shape(
                    plan,
                    self.model,
                    batch_size=self.config.data.batch_size,
                    max_seq_length=self.config.data.max_seq_length,
                    ulysses_size=self.config.distributed.ulysses_parallel_size,
                )
            efsdp = self.parallel_state.expert_fully_shard_parallel_size
            moonep_efsdp = plan.dispatcher == "moonep" and efsdp > 1
            from fsdp_turbo.quantization.cache import cached_weight_quant

            quant_plan = self.config.quantization.quantization_plan
            self.model = expert_parallelize_modules(
                self.model,
                self.parallel_state.get_ep_device_mesh(),
                plan,
                edp_mesh=self.parallel_state.get_device_mesh("edp"),
                quantization_options=dict(
                    enable_lp_all_gather=quant_plan.enable_fsdp_low_precision_all_gather,
                    fsdp_world_size=efsdp,
                    fsdp_low_precision_all_gather_mode=quant_plan.fsdp_low_precision_all_gather_mode,
                    weight_quant_fn=cached_weight_quant,
                ),
            )
            if plan.dispatcher != "moonep" or moonep_efsdp:
                self.model = expert_fully_shard_modules(
                    self.model,
                    self.parallel_state.get_device_mesh("edp_efsdp"),
                    plan,
                    self.config.distributed.fsdp_plan,
                    enable_lp_all_gather=(
                        self.config.quantization.quantization_plan.enable_fsdp_low_precision_all_gather
                    ),
                )

    def apply_vp_modules(self):
        """Apply vocabulary parallelism, then V-FSDP on top of the VP shard.

        VP shards ``[vocab, dim]`` embedding weights along the vocab dim and
        replaces their forward with the all-to-all dispatcher; V-FSDP then
        optionally applies ``fully_shard`` on top.  Must run BEFORE
        ``apply_fsdp_modules``: ``validate_vp_config`` has already removed the
        V-FSDP patterns from the FSDP plan and, for singleton V-FSDP, added
        them to its ignored_modules so the VP DTensor parameters stay outside
        ancestor FSDP units.
        """
        vp_plan = self.config.distributed.vp_plan
        if vp_plan is None:
            return
        self.model = vocab_parallelize_modules(
            self.model,
            self.parallel_state.get_vp_device_mesh(),
            vp_plan,
        )
        self.model = vocab_fully_shard_modules(
            self.model,
            self.parallel_state.get_device_mesh("vdp_vfsdp"),
            vp_plan,
            self.config.distributed.fsdp_plan,
        )

    def apply_router_replay_modules(self) -> None:
        """Install model-agnostic MoE Rollout Routing Replay hooks before recompute/FSDP."""
        plan = self.config.rl_accelerate.router_replay_plan
        if not plan.enabled:
            return
        cp_size = self.parallel_state.get_cp_group_size()
        cp_rank = self.parallel_state.get_cp_rank() if cp_size > 1 else 0
        controller = router_replay_modules(
            self.model,
            plan,
            cp_rank=cp_rank,
            cp_size=cp_size,
            zigzag=uses_hybrid_cp_zigzag_layout(self.config.distributed.cp_plan),
        )
        self.router_replay_controller = controller
        if controller is not None:
            from contextlib import nullcontext

            controller_ref = weakref.ref(controller)

            def _replay_context_factory(module):
                ctrl = controller_ref()
                return nullcontext() if ctrl is None else ctrl.capture_replay_context(module)

            register_replay_context(_replay_context_factory)
            weakref.finalize(controller, unregister_replay_context, _replay_context_factory)

    def apply_module_patches(self):
        """Apply configured replacements before FSDP wraps the model.

        Each configured target must match either a module-level callable or at
        least one module in ``self.model.named_modules()``. Failing early keeps
        a misspelled or architecture-specific target from silently disabling a
        required patch.
        """
        for spec in self.config.module_patches:
            self.model, matched = apply_module_patches(self.model, spec)
            if not matched:
                raise RuntimeError(f"Configured module patch did not match the model: target={spec['target']!r}.")

    def _get_swap_manager(self) -> SwapManager:
        if self.swap_manager is None:
            self.swap_manager = SwapManager(self.config.memory.swap_plan)
        return self.swap_manager

    def apply_recompute_modules(self) -> None:
        """Apply recomputation with optional input swapping and replay contexts."""
        memory = self.config.memory
        if not memory.recompute:
            return
        from contextlib import nullcontext
        from fsdp_turbo.quantization import get_mxfp8linear_config

        quant_plan = self.config.quantization.quantization_plan
        quant_config = get_mxfp8linear_config(quant_plan) if quant_plan._recompute_aware else None

        from fsdp_turbo.memory.op_replay.op_replay import build_op_replay_context_fn
        from fsdp_turbo.memory.recompute.recompute import compose_checkpoint_contexts

        replay_context = None
        if memory.op_replay_scopes:
            replay_context = build_op_replay_context_fn(
                self.model,
                memory.op_replay_scopes,
                False,
                self._get_swap_manager().get_cache("op_replay"),
            )

        plan = memory.recompute_plan
        swap_inputs = isinstance(plan, RecomputePlanConfig) and plan.swap_inputs
        input_context: CheckpointInputContextFactory = nullcontext
        if swap_inputs:
            from fsdp_turbo.memory.act_stash.act_stash import ActStashHooks

            input_context = partial(ActStashHooks, self._get_swap_manager().get_cache("act_stash"))

        def mxfp8_context_factory(module):
            contexts = [] if replay_context is None else [replay_context]
            if module is not None and quant_config is not None:
                quant_config.recompute_mark_fn(module)
                contexts.append(lambda: (nullcontext(), quant_config.recompute_context_fn(module)))
            return compose_checkpoint_contexts(contexts)

        self.model = recompute_modules(
            self.model,
            plan,
            context_fn_factory=mxfp8_context_factory,
            reject_nested=bool(memory.op_replay_scopes) or swap_inputs,
            input_context=input_context,
        )

    def apply_swap_activation_modules(self) -> None:
        """Install the selected activation offload after recompute, before FSDP.

        Stash shares the instance cache with checkpoint inputs and op replay.
        Legacy keeps its existing implementation.
        """
        if not self.config.memory.swap_activation:
            return
        plan = self.config.memory.swap_activation_plan
        if plan.impl == "stash":
            from fsdp_turbo.memory.act_stash.act_stash import apply_act_stash_modules

            cache = self._get_swap_manager().get_cache("actstash")
            self.model = apply_act_stash_modules(self.model, plan.apply_modules, cache)
            return
        from fsdp_turbo.memory.memfabric_adapter import get_activation_backend
        from fsdp_turbo.memory.swap_activation.swap_activation import (
            swap_activation_modules,
        )

        backend = None
        if self.config.memory.swap_backend == "bigmemory":
            backend = get_activation_backend()

        self.model = swap_activation_modules(
            self.model, self.config.memory.swap_activation_plan.apply_modules, backend=backend
        )

    def on_step_end(self) -> None:
        """Release shared swap resources after backwards and optimizer.zero_grad().

        BaseTrainer calls this once per optimizer step. Custom training loops
        must do the same; retained graphs must not cross this boundary.
        """
        if self.swap_manager is not None:
            self.swap_manager.step_end()
        if self.router_replay_controller is not None:
            self.router_replay_controller.clear()

    def _capture_tp_info_on_mx_linear(self):
        quantization_plan = self.config.quantization.quantization_plan
        quantization_enabled = quantization_plan.converters or quantization_plan.quant_recipe
        if self.config.distributed.tensor_parallel_size <= 1 or not quantization_enabled:
            return
        from torch.distributed.tensor import Shard, Partial
        from fsdp_turbo.utils.str_match import module_name_match

        tp_mesh = self.parallel_state.get_device_mesh("tp")
        colwise = self.config.distributed.tp_plan.colwise_parallel or []
        rowwise = self.config.distributed.tp_plan.rowwise_parallel or []
        for name, mod in self.model.named_modules():
            # Quantized linears (MXFP8 / W8A16 / W4A16) carry _tp_mesh /
            # _tp_output_placements attributes reserved for the
            # framework's TP info injection.
            if not (hasattr(mod, '_tp_mesh') and hasattr(mod, '_tp_output_placements')):
                continue
            if any(module_name_match(p, name) for p in colwise):
                mod._tp_mesh = tp_mesh
                mod._tp_output_placements = [Shard(-1)]
            elif any(module_name_match(p, name) for p in rowwise):
                mod._tp_mesh = tp_mesh
                mod._tp_output_placements = [Partial()]

    def apply_chunk_batch_modules(self):
        if not self.config.memory.chunk_batch:
            return
        self.model = chunk_batch_modules(self.model, self.config.memory.chunk_batch_plan)

    def apply_quantization_modules(self) -> None:
        """Apply quantization based on quantization_format + quantization_recipe."""
        plan = self.config.quantization.quantization_plan
        if not (plan.quant_recipe or plan.converters):
            return
        try:
            from fsdp_turbo.quantization import apply_quantization_plan

            apply_quantization_plan(
                self.model,
                plan,
                ep_plan=self.config.distributed.ep_plan,
                ep_size=self.config.distributed.expert_parallel_size,
                efsdp_size=self.config.distributed.expert_fully_shard_parallel_size,
            )
        except Exception as e:
            raise RuntimeError("Failed to convert quantization plan") from e

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def export_hf_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        include_frozen_vocab: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Convert gathered ``(name, tensor)`` training weights to Hugging Face format.

        Input contract for external callers:
            - **Frozen vocabulary**: For a standalone checkpoint, set
              ``include_frozen_vocab=True`` to stream immutable source tensors
              on global rank 0 after the gathered weights. Other ranks must
              still drain the ordinary stream. The caller coordinates I/O errors.
              Keep the default for rollout synchronization.
            - **Pre-gathered tensors**: This method does **not** perform FSDP or EP
              collective communication. Callers must gather sharded parameters (e.g.,
              ``param.full_tensor()`` for ``DTensor``) into complete rank-local
              ``torch.Tensor`` objects before passing ``weights``.
            - **Unwrapped parameter names**: Each ``name`` must be relative to the
              underlying model root (``self.model``, or ``self.model._fsdp_wrapped_module``
              under FSDP1), with wrapper prefixes such as ``_checkpoint_wrapped_module.``
              and ``_orig_mod.`` already stripped. This method does not strip prefixes.
            - **Dtype preservation**: Tensor dtypes are preserved by default unless a
              model-specific hook converts them. Under mixed-precision setups (e.g.,
              ``model_dtype=fp32`` syncing to a BF16 inference engine), callers should
              cast to the target dtype explicitly.

        Dispatch behavior:
            - If the wrapped model defines a callable ``export_hf_weights(weights)``
              hook (checked on ``self.model`` first, then ``self.model._fsdp_wrapped_module``
              for FSDP1), delegates to that hook. The hook **must** return a lazy
              ``Iterator`` (typically a ``Generator`` using ``yield``) so full weights
              are never materialized in memory; returning an eager container (e.g.,
              ``list``, ``tuple``, or ``dict``) raises ``TypeError``.
            - Without a model hook, ordinary weights pass through unchanged.
              With ``include_frozen_vocab=True``, rank 0 appends the frozen tensors
              after the ordinary stream, with or without a model hook.

        Example:
            .. code-block:: python

                def iter_gathered(turbo, target_dtype):
                    for name, param in turbo.model.named_parameters():
                        clean_name = ".".join(
                            part
                            for part in name.split(".")
                            if part not in ("_checkpoint_wrapped_module", "_orig_mod")
                        )
                        tensor = param.full_tensor() if hasattr(param, "full_tensor") else param.detach()
                        yield clean_name, tensor.to(target_dtype)

                for hf_name, hf_tensor in turbo.export_hf_weights(iter_gathered(turbo, torch.bfloat16)):
                    inference_engine.load_weight(hf_name, hf_tensor)
        """
        export_fn = getattr(self.model, "export_hf_weights", None)
        if not callable(export_fn):
            wrapped = getattr(self.model, "_fsdp_wrapped_module", None)
            export_fn = getattr(wrapped, "export_hf_weights", None)
        if callable(export_fn):
            exported = export_fn(weights)
            if not isinstance(exported, Iterator):
                raise TypeError(
                    "Model export_hf_weights hook must return a lazy Iterator/Generator "
                    f"to avoid materializing full model weights in memory, got {type(exported).__name__}"
                )
        else:
            exported = iter(weights)
        if include_frozen_vocab:
            from fsdp_turbo.distributed.vocab_parallel.frozen import _iter_frozen_weights

            return chain(exported, _iter_frozen_weights(self.model))
        return exported

    def close(self) -> None:
        """Close the active EP runtime on all ranks after backward and before group teardown."""
        runtime = getattr(self.model, "_moonep_runtime", None) or getattr(self.model, "_mega_moe_runtime", None)
        if runtime is not None:
            runtime.close()
