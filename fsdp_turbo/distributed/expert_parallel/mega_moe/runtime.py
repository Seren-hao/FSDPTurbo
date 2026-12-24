# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Execute per-layer MegaMoE calls on the eager or fused EP layout."""

import logging
import socket
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from typing import Protocol

import torch
from torch.distributed import ProcessGroup
from torch.distributed.nn import functional as distributed_functional
from torch.nn import functional

from fsdp_turbo.ops.mega_moe import mega_moe
from fsdp_turbo.utils.env import deepep_shmem_endpoint
from fsdp_turbo.utils.log import print_rank

from ..utils import is_backward_recompute
from .redispatch import _RedispatchCall, _RedispatchMetadata, prepare_bf16_redispatch

logger = logging.getLogger(__name__)


class SharedExpertCallback(Protocol):
    """Run the shared branch, optionally linking its input to a backward dependency.

    Return the shared output and retain it for the caller's final branch sum.
    Apply input_transform to the original model input before shared computation.
    """

    def __call__(self, input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor:
        """Compute the shared output with the model's original input dtype."""


@dataclass(frozen=True)
class MegaMoeLayerSpec:
    """Describe packed SwiGLU or SiTU-GLU experts and the per-rank input token capacity.

    ``hidden_size`` is H, ``intermediate_size`` is I and ``local_experts`` is
    E_local. Weights have shapes [E_local, 2I, H] and [E_local, H, I] in the
    canonical layout, or the transposed [E_local, H, 2I] / [E_local, I, H]
    when ``k_major_weights`` is set. ``topk`` is the number of global expert
    IDs per token. ``activation`` selects the FFN and fixes the meaning of
    ``act_betas``: the ``"swiglu"`` hard clamp limit (``None`` disables), or
    the ``"situglu"`` ``(beta_gate, beta_up)`` softcap tuple (``beta_up`` 0
    keeps the up branch linear). ``fixed_router`` requires identical
    round-robin expert IDs across calls, as produced by
    fixed_router_for_debug, and enables deterministic capacity budgeting and
    redispatch metadata reuse on NPU.
    """

    hidden_size: int
    intermediate_size: int
    local_experts: int
    max_tokens: int
    topk: int
    activation: str = "swiglu"
    act_betas: float | tuple[float, float] | None = None
    fixed_router: bool = False
    k_major_weights: bool = False


class MegaMoeRuntime(Protocol):
    """Run layers for one EP group and close collectively after backward."""

    specs: tuple[MegaMoeLayerSpec, ...]
    closed: bool

    def forward(
        self,
        layer: int,
        hidden: torch.Tensor,
        indices: torch.Tensor,
        probabilities: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        *,
        shared_expert: SharedExpertCallback | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return routed output [M,H] and non-differentiable int32 counts [E_local].

        Direct backend calls require normalized contiguous inputs. Use run_mega_moe
        for differentiable BF16 conversion, FSDP weight snapshots and the
        spec-declared k-major transpose into the canonical kernel layout.
        """

    def close(self) -> None:
        """Release resources after the caller completes all required backward."""


def _checked_layer(runtime: MegaMoeRuntime, layer: int, tokens: int, indices: torch.Tensor) -> MegaMoeLayerSpec:
    """Resolve a registered layer and check the token and top-k dimensions."""
    if runtime.closed:
        raise RuntimeError("MegaMOE runtime is closed.")
    specs = runtime.specs
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < len(specs):
        raise ValueError(f'MegaMoE layer must be an integer in [0, {len(specs)}).')
    spec = specs[layer]
    if not 0 < tokens <= spec.max_tokens or indices.shape != (tokens, spec.topk):
        raise ValueError("MegaMOE token/top-k capacity mismatch.")
    return spec


class EagerMegaMoeRuntime:
    """Pure-Torch EP reference; transient padding preserves the original inputs."""

    def __init__(self, specs: tuple[MegaMoeLayerSpec, ...], group: ProcessGroup | None) -> None:
        self.specs = specs
        self.group = group
        self.closed = False

    def forward(
        self,
        layer: int,
        hidden: torch.Tensor,
        indices: torch.Tensor,
        probabilities: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        *,
        shared_expert: SharedExpertCallback | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather variable lengths, evaluate local experts, then combine autograd contributions."""
        spec = _checked_layer(self, layer, hidden.shape[0], indices)
        if shared_expert is not None:
            shared_expert()
        rank = torch.distributed.get_rank(self.group) if self.group is not None else 0
        size = torch.distributed.get_world_size(self.group) if self.group is not None else 1
        if not bool(((indices >= 0) & (indices < spec.local_experts * size)).all()):
            raise ValueError("MegaMOE requires global expert IDs in the EP ownership range.")
        if self.group is not None:
            lengths = [torch.zeros(1, dtype=torch.int64, device=hidden.device) for _ in range(size)]
            local_length = torch.tensor([hidden.shape[0]], device=hidden.device)
            torch.distributed.all_gather(lengths, local_length, group=self.group)
            lengths = [int(length.item()) for length in lengths]
            maximum = max(lengths)

            def gather(value):
                padded = functional.pad(value, (0, 0, 0, maximum - value.shape[0]))
                chunks = distributed_functional.all_gather(padded, group=self.group)
                return torch.cat([chunk[:length] for chunk, length in zip(chunks, lengths, strict=True)])

            hidden, probabilities, indices = gather(hidden), gather(probabilities), gather(indices)

        output, counts = mega_moe(
            hidden,
            indices,
            probabilities,
            gate_up,
            down,
            expert_offset=rank * spec.local_experts,
            activation=spec.activation,
            act_betas=spec.act_betas,
        )
        if self.group is not None:
            start = sum(lengths[:rank])
            output = distributed_functional.all_reduce(output, group=self.group)[start : start + lengths[rank]]
        return output.to(hidden.dtype), counts

    def close(self) -> None:
        """Mark the reference closed; the caller owns its process group."""
        self.closed = True


def _max_recv_tokens(specs: tuple[MegaMoeLayerSpec, ...], tokens: int, size: int) -> int:
    """Bound receive rows for uniform debug routing or worst-case real routing."""
    capacity = 0
    for spec in specs:
        received = tokens * size * min(spec.local_experts, spec.topk)
        if spec.fixed_router:
            experts = size * spec.local_experts
            per_expert = ((tokens + experts - 1) // experts) * spec.topk
            received = min(received, size * spec.local_experts * per_expert)
        capacity = max(capacity, received)
    return (capacity + 127) // 128 * 128


class _SharedBackwardOrder(torch.autograd.Function):
    """Finish shared backward before routed backward, without adding a gradient."""

    @staticmethod
    def forward(ctx, hidden, routed, after_shared):
        ctx.after_shared = after_shared
        return hidden.view_as(hidden)

    @staticmethod
    def backward(ctx, gradient):
        # A None contribution keeps the routed dependency without a zero tensor.
        ctx.after_shared()
        return gradient, None, None


class NpuMegaMoeRuntime:
    """Adapt uniform layers to one lazily constructed BF16 SymmBuffer.

    DeepEP owns autograd state, buffer lifetime and SHMEM. All ranks invoke the
    module on its construction stream with fixed equal EP token counts and the
    same gradient mode, then finish backward before close.
    """

    def __init__(
        self,
        specs: tuple[MegaMoeLayerSpec, ...],
        group: ProcessGroup,
        endpoint: str,
        *,
        redispatch: bool = False,
    ) -> None:
        try:
            from deep_ep_experimental.megamoe import SymmBuffer
        except ImportError as error:
            raise RuntimeError("MegaMoE BF16 requires DeepEP main with DEEPEP_BUILD_MEGAMOE=ON.") from error
        self.buffer_type = SymmBuffer
        self.specs = specs
        self.endpoint = endpoint
        self.redispatch = redispatch
        self._redispatch_metadata: _RedispatchMetadata | None = None
        self._shared_stream = None
        self._redispatch_stream = None
        self.buffer = None
        self.closed = False
        # Isolate DeepEP's one-time bootstrap collectives from FSDP prefetch.
        ranks = torch.distributed.get_process_group_ranks(group)
        self.control_group = torch.distributed.new_group(
            ranks=ranks,
            backend=torch.distributed.get_backend(group),
            use_local_synchronization=len(ranks) < torch.distributed.get_world_size(),
        )

    def forward(
        self,
        layer: int,
        hidden: torch.Tensor,
        indices: torch.Tensor,
        probabilities: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        *,
        shared_expert: SharedExpertCallback | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a layer through DeepEP with shape-derived capacity.

        With Redispatch enabled, replaying this forward during backward
        raises RuntimeError before starting any expert communication.
        """
        if self.redispatch and is_backward_recompute():
            raise RuntimeError(
                f"MegaMoE layer {layer} is being replayed with mega_moe_redispatch enabled. "
                "Exclude routed experts from memory.recompute_plan or disable mega_moe_redispatch."
            )
        spec = _checked_layer(self, layer, hidden.shape[0], indices)
        self._ensure_buffer(spec, hidden.shape[0])
        caller_stream = self._prepare_shared_stream() if shared_expert is not None else None
        redispatch_call = None
        if self.redispatch and torch.is_grad_enabled():
            # Metadata is collective. A local requires_grad flag must not change EP call order.
            metadata = self._prepare_redispatch(spec, indices)
            if any(t.requires_grad for t in (hidden, probabilities, gate_up, down)):
                redispatch_call = _RedispatchCall(
                    hidden, probabilities, metadata, self._redispatch_stream, caller_stream
                )
        output, counts = self._run_routed(spec, redispatch_call, hidden, indices, probabilities, gate_up, down)
        if shared_expert is not None:
            self._run_shared(shared_expert, caller_stream, output, redispatch_call)
        return output, counts

    def _prepare_redispatch(self, spec: MegaMoeLayerSpec, indices: torch.Tensor) -> _RedispatchMetadata:
        if spec.fixed_router and self._redispatch_metadata is not None:
            return self._redispatch_metadata
        metadata = prepare_bf16_redispatch(indices, self.control_group, spec.local_experts, self.buffer.max_recv_tokens)
        if spec.fixed_router:
            self._redispatch_metadata = metadata
        return metadata

    def _run_routed(
        self, spec: MegaMoeLayerSpec, redispatch_call: _RedispatchCall | None, *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.buffer.dispatch_rebuilder = redispatch_call.rebuild if redispatch_call is not None else None
        try:
            return mega_moe(
                *inputs,
                buffer=self.buffer,
                activation=spec.activation,
                act_betas=spec.act_betas,
            )
        finally:
            self.buffer.dispatch_rebuilder = None

    def _prepare_shared_stream(self) -> torch.Stream:
        caller_stream = torch.accelerator.current_stream()
        if self._shared_stream is None:
            self._shared_stream = torch.accelerator.Stream()
        if self.redispatch and torch.is_grad_enabled() and self._redispatch_stream is None:
            self._redispatch_stream = torch.accelerator.Stream()
        # Fork before launching routed work so the two branches can overlap.
        self._shared_stream.wait_stream(caller_stream)
        return caller_stream

    def _run_shared(
        self,
        shared_expert: SharedExpertCallback,
        caller_stream: torch.Stream,
        output: torch.Tensor,
        redispatch_call: _RedispatchCall | None,
    ) -> None:
        def transform(shared_hidden: torch.Tensor) -> torch.Tensor:
            shared_hidden.record_stream(self._shared_stream)
            if not output.requires_grad:
                return shared_hidden
            return _SharedBackwardOrder.apply(
                shared_hidden, output, lambda: caller_stream.wait_stream(self._shared_stream)
            )

        with torch.profiler.record_function('MegaMoE.shared.forward'), torch.accelerator.stream(self._shared_stream):
            shared_output = shared_expert(transform)
            if redispatch_call is not None and output.requires_grad and shared_output.requires_grad:
                shared_output.register_hook(redispatch_call.prefetch)
        shared_output.record_stream(caller_stream)
        caller_stream.wait_stream(self._shared_stream)

    def _ensure_buffer(self, spec: MegaMoeLayerSpec, tokens: int) -> None:
        """Agree on fixed call size and initialize the shared resources once."""
        if self.buffer is not None:
            expected = self.buffer.num_max_tokens_per_rank
            if tokens != expected:
                raise ValueError(
                    f"MegaMoE NPU requires a fixed token count across calls: expected {expected}, "
                    f"got {tokens}. Use equal-sized chunks and pad or drop a short tail before expert routing."
                )
            return

        size = torch.distributed.get_world_size(self.control_group)
        peers = [None] * size
        torch.distributed.all_gather_object(peers, (tokens, socket.gethostname()), group=self.control_group)
        if any(count != tokens for count, _ in peers):
            raise ValueError("MegaMoE NPU requires equal token counts on all EP ranks.")
        peer_hosts = [host for _, host in peers]
        host_runs = [(host, len(list(ranks))) for host, ranks in groupby(peer_hosts)]
        uniform_nodes = len({count for _, count in host_runs}) == 1
        contiguous_nodes = len(host_runs) == len(set(peer_hosts))
        # DeepEP uses zero to disable topology-aware peer ordering.
        ranks_per_node = host_runs[0][1] if uniform_nodes and contiguous_nodes else 0
        print_rank(logger.info, f"MegaMoE BF16 topology: EP={size}, ranks_per_node={ranks_per_node}.")
        with deepep_shmem_endpoint(self.endpoint):
            self.buffer = self.buffer_type(
                self.control_group,
                num_experts=spec.local_experts * size,
                num_max_tokens_per_rank=tokens,
                num_topk=spec.topk,
                hidden=spec.hidden_size,
                intermediate_hidden=spec.intermediate_size,
                mma_type="bf16xbf16",
                ranks_per_node=ranks_per_node,
                need_grad=True,
                gmm1_save_type="none" if self.redispatch else "bf16",
                save_dispatched_x=not self.redispatch,
                max_recv_tokens=_max_recv_tokens(self.specs, tokens, size),
            )

    def close(self) -> None:
        """Collectively close DeepEP after all required backward calls."""
        if self.closed:
            return
        if self._shared_stream is not None:
            self._shared_stream.synchronize()
        if self._redispatch_stream is not None:
            self._redispatch_stream.synchronize()
        if self.buffer is not None:
            self.buffer.destroy()
        self._redispatch_metadata = None
        torch.distributed.destroy_process_group(self.control_group)
        self.closed = True
