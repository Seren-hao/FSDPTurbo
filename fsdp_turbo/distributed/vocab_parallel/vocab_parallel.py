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
"""Vocabulary-parallel (VP) sharding for huge embedding tables.

The VP analogue of ``expert_parallel/expert_parallel.py``: a ``[vocab, dim]``
embedding weight is ``distribute_tensor``-sharded along the vocab dim
(dim 0, ``Shard(0)`` on the ``vp`` mesh) exactly like MoE experts are split
along the expert dim.  The vp group doubles as a data-parallel group (ranks
embed DIFFERENT tokens), so the module's ``forward`` is replaced with the
all-to-all dispatcher in ``vp_dispatcher``.
"""

import logging
import types
from functools import partial

import torch
from torch.distributed import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from fsdp_turbo.fsdp_turbo_config import VPPlanConfig
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.str_match import module_name_match

from .vocab_sparse_grad import VocabRowGrad, add_vocab_grad_norm_stat
from .vp_dispatcher import _prepare_lookup, vocab_parallel_embedding_forward

logger = logging.getLogger(__name__)


def get_vp_modules(model: torch.nn.Module, plan: VPPlanConfig) -> list[torch.nn.Embedding]:
    """Resolve each configured embedding once, in plan order."""
    modules = []
    seen = set()
    named_modules = tuple(model.named_modules())
    for pattern in plan.apply_modules:
        matched = []
        for name, module in named_modules:
            if module_name_match(pattern, name):
                if not isinstance(module, torch.nn.Embedding):
                    raise TypeError(f"[Vocabulary Parallel] Module <{name}> must be nn.Embedding.")
                matched.append((name, module))
        if not matched:
            raise RuntimeError(f"[Vocabulary Parallel] No module matched pattern <{pattern}>.")
        for name, module in matched:
            if id(module) in seen:
                continue
            seen.add(id(module))
            print_rank(logger.info, f"[Vocabulary Parallel]: Apply VP to module <{name}>")
            modules.append(module)
    return modules


def _get_forward_fn(vp_group):
    def forward(module, input_ids):
        return vocab_parallel_embedding_forward(module, input_ids, vp_group)

    return forward


def vocab_parallelize_modules(
    model: torch.nn.Module,
    vp_mesh: DeviceMesh,
    plan: VPPlanConfig,
) -> torch.nn.Module:
    """Shard matched embedding weights along the vocabulary dimension.

    For frozen plans, all ranks in the default process group must call this
    function to load the local rows prepared by load_frozen_vocab_model.
    Other meta host shards must be initialized by the caller before lookup.
    """
    vp_group = vp_mesh.get_group()
    vp_rank = torch.distributed.get_rank(vp_group)
    vp_size = torch.distributed.get_world_size(vp_group)

    host_mesh = None
    replica_group = None
    if plan.host_by_cpu:
        replicas = torch.distributed.get_world_size() // vp_size
        host_mesh = init_device_mesh("cpu", (replicas, 1, vp_size), mesh_dim_names=("vdp", "vfsdp", "vp"))
        if host_mesh.get_local_rank("vp") != vp_rank:
            raise ValueError("Host VP requires the same rank ordering as the vdp/vfsdp/vp vocabulary mesh.")
        replica_group = host_mesh.get_group("vdp")

    embeddings = get_vp_modules(model, plan)
    if plan.freeze and not all(hasattr(module, "_vp_frozen_parts") for module in embeddings):
        raise ValueError("Initialize frozen host embeddings with load_frozen_vocab_model before wrapping")
    for module in embeddings:
        if isinstance(module.weight, DTensor):
            raise RuntimeError("[Vocabulary Parallel] Embedding weight is already distributed.")
        if module.max_norm is not None:
            raise ValueError("[Vocabulary Parallel] nn.Embedding.max_norm is not supported.")
        if module.scale_grad_by_freq:
            raise ValueError("[Vocabulary Parallel] nn.Embedding.scale_grad_by_freq is not supported.")
        if module.sparse:
            raise ValueError("[Vocabulary Parallel] Sparse embedding gradients are not supported.")
        chunk_rows = (module.num_embeddings + vp_size - 1) // vp_size
        start = min(vp_rank * chunk_rows, module.num_embeddings)
        local_rows = min(chunk_rows, module.num_embeddings - start)
        weight = module.weight.detach()
        if host_mesh is not None:
            if module.padding_idx is not None:
                raise ValueError("Host VP does not support padding_idx.")
            local_weight = torch.empty(
                (local_rows, module.embedding_dim),
                device="cpu",
                dtype=weight.dtype,
                pin_memory=vp_mesh.device_type != "cpu",
            )
            if not weight.is_meta:
                local_weight.copy_(weight.narrow(0, start, local_rows))
                if replicas > 1:
                    source = torch.distributed.get_global_rank(replica_group, 0)
                    torch.distributed.broadcast(local_weight, src=source, group=replica_group)
            distributed_weight = DTensor.from_local(
                local_weight,
                host_mesh,
                [Replicate(), Replicate(), Shard(0)],
                run_check=False,
                shape=weight.shape,
                stride=(module.embedding_dim, 1),
            )
        elif weight.device.type != vp_mesh.device_type and not weight.is_meta:
            local_weight = weight.narrow(0, start, local_rows)
            local_weight = local_weight.to(vp_mesh.device_type)
            distributed_weight = DTensor.from_local(
                local_weight,
                vp_mesh,
                [Shard(0)],
                run_check=False,
                shape=weight.shape,
                stride=(module.embedding_dim, 1),
            )
        else:
            distributed_weight = distribute_tensor(weight, vp_mesh, [Shard(0)])
        if plan.freeze:
            module.weight = distributed_weight
        else:
            module.register_parameter(
                "weight",
                torch.nn.Parameter(distributed_weight, requires_grad=module.weight.requires_grad),
            )
        if host_mesh is not None:
            module._vp_row_grad = VocabRowGrad(
                local_weight.shape,
                vp_group,
                plan.device_merge,
                plan.async_offload,
                replica_group if replicas > 1 else None,
                plan.device_sort,
            )
            module._vp_plan = plan
            if plan.prefetch:
                module.vp_prefetch = partial(_prepare_lookup, module, vp_group=vp_group, prefetch=True)
            if module.weight.requires_grad:
                module.custom_clip_grad_norm = _host_vocab_clip_grad_norm
        module._vp_weight_placement = "host" if host_mesh is not None else "device"
        module._vp_vocab_start_index = start
        module._vp_vocab_end_index = start + local_rows
        # V-FSDP normally applies the global gradient divisor during its
        # reduce-scatter. The pure-VP path overrides this when V-FSDP is a
        # singleton and therefore skipped.
        module._vp_gradient_divide_factor = 1.0
        module._vp_output_dtype = None
        module.forward = types.MethodType(_get_forward_fn(vp_group), module)

        local_shape = tuple(module.weight.to_local().shape)
        print_rank(
            logger.info,
            f"[Vocabulary Parallel]: rank={vp_rank}/{vp_size}, local weight shape={local_shape}, "
            f"vocab range=[{module._vp_vocab_start_index}, {module._vp_vocab_end_index})",
        )
    if plan.freeze:
        from .frozen import _load_frozen_tables

        _load_frozen_tables(embeddings)
    if host_mesh is not None:
        # Cache modules rather than parameters: materialization can replace a weight.
        model._vocab_embeddings = (*getattr(model, "_vocab_embeddings", ()), *embeddings)
        model._get_sparse_row_grads = host_vocab_row_grads
    return model


@torch.no_grad()
def _host_vocab_clip_grad_norm(
    model: torch.nn.Module,
    modules: list[torch.nn.Embedding],
    max_norm: float,
    norm_type: int | float,
    group: torch.distributed.ProcessGroup | None,
    *,
    keep_on_device: bool = False,
) -> float:
    """Clip dense and host row gradients together and return the norm before clipping.

    All ranks must visit the same trainable embeddings in the same order after the last backward.
    If more gradients accumulate, repeat clipping on all replicas before the optimizer step.
    """
    from fsdp_turbo.training.clip_grads import clip_grad_by_norm, compute_grad_norm

    # A weight may have been frozen after the clipping handler was registered.
    row_grads = {module.weight: module._vp_row_grad for module in modules if module.weight.requires_grad}
    for ledger in row_grads.values():
        ledger.start_replica_sync()
    dense = [parameter for parameter in model.parameters() if parameter not in row_grads]
    dense_norm = compute_grad_norm(dense, norm_type, group=group, return_tensor=True)
    total = dense_norm if norm_type == torch.inf else dense_norm.pow(norm_type)
    total = add_vocab_grad_norm_stat(total, row_grads.values(), norm_type)
    total_norm = float(total if norm_type == torch.inf else total.pow(1.0 / norm_type))
    if total_norm == 0.0 or max_norm <= 0.0:
        return total_norm
    coefficient = max_norm / (total_norm + 1e-6)
    if coefficient < 1.0:
        clip_grad_by_norm(dense, max_norm, total_norm, keep_on_device=keep_on_device)
        for ledger in row_grads.values():
            ledger.scale(coefficient)
    return total_norm


def host_vocab_row_grads(model: torch.nn.Module) -> dict[torch.nn.Parameter, VocabRowGrad]:
    """Pair the current host vocabulary weights with their embedding-owned row accumulators."""
    return {module.weight: module._vp_row_grad for module in model.modules() if hasattr(module, "_vp_row_grad")}
