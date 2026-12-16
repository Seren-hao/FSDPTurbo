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

"""Restore BF16 inputs in DeepEP's expert/source/token/slot row order."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import distributed as dist
from torch.distributed import ProcessGroup


@dataclass(frozen=True)
class _RedispatchMetadata:
    group: ProcessGroup
    max_recv_tokens: int
    rows: int
    send_splits: list[int]
    recv_splits: list[int]
    source_rows: torch.Tensor
    send_order: torch.Tensor
    recv_order: torch.Tensor


@torch.no_grad()
def prepare_bf16_redispatch(
    indices: torch.Tensor,
    group: ProcessGroup,
    local_experts: int,
    max_recv_tokens: int,
) -> _RedispatchMetadata:
    """Prepare one route layout collectively before its matching forward.

    Expert IDs have shape [tokens, top-k] and are valid and distinct per token.
    All EP members prepare in the same order. Capacity failures are agreed
    collectively before payload exchange. The result owns its permutation
    tensors independently of the input indices and may be reused only for
    an identical routing layout, with payloads on the preparation device/stream.
    """
    size = dist.get_world_size(group)
    experts = size * local_experts
    counts = torch.bincount(indices.reshape(-1).long(), minlength=experts).reshape(size, local_experts)
    received_counts = torch.empty_like(counts)
    dist.all_to_all_single(received_counts, counts, group=group)
    send_counts = counts.sum(dim=1)
    recv_counts = received_counts.sum(dim=1)
    overflow = (recv_counts.sum() > max_recv_tokens).to(torch.int32).reshape(1)
    dist.all_reduce(overflow, op=dist.ReduceOp.MAX, group=group)
    # Publish lengths and the collective capacity result with one host read.
    control = torch.cat((send_counts, recv_counts, overflow.to(counts.dtype))).tolist()
    send_splits, recv_splits = control[:size], control[size : 2 * size]
    rows = sum(recv_splits)
    if control[-1]:
        raise ValueError('MegaMoE redispatch exceeds max_recv_tokens on an EP member.')

    # Sorting global expert IDs preserves each source's original token/slot order.
    send_order = torch.argsort(indices.reshape(-1), stable=True)
    source_rows = torch.div(send_order, indices.shape[1], rounding_mode='floor')
    expert_ids = torch.arange(local_experts, device=indices.device).repeat(size)
    recv_experts = torch.repeat_interleave(expert_ids, received_counts.reshape(-1), output_size=rows)
    recv_order = torch.argsort(recv_experts, stable=True)
    return _RedispatchMetadata(
        group, max_recv_tokens, rows, send_splits, recv_splits, source_rows, send_order, recv_order
    )


@torch.no_grad()
def start_bf16_redispatch(
    hidden: torch.Tensor,
    probabilities: torch.Tensor,
    metadata: _RedispatchMetadata,
    *,
    asynchronous: bool = True,
) -> _PendingRedispatch:
    """Post X/p exchanges in EP order and retain all transport storage.

    Payload shapes and stream readiness must match the prepared layout.
    Call finish_bf16_redispatch on this stream before consuming or releasing
    the receive buffers. Asynchronous calls return before communication finishes.
    """

    def exchange(values):
        received = values.new_empty((metadata.rows, *values.shape[1:]))
        work = dist.all_to_all_single(
            received, values, metadata.recv_splits, metadata.send_splits, group=metadata.group, async_op=asynchronous
        )
        return received, work

    send_tokens = hidden.index_select(0, metadata.source_rows)
    send_weights = probabilities.reshape(-1).index_select(0, metadata.send_order)
    recv_tokens, token_work = exchange(send_tokens)
    recv_weights, weight_work = exchange(send_weights)
    return _PendingRedispatch(metadata, send_tokens, send_weights, recv_tokens, recv_weights, (token_work, weight_work))


@dataclass(frozen=True)
class _PendingRedispatch:
    metadata: _RedispatchMetadata
    send_tokens: torch.Tensor
    send_weights: torch.Tensor
    recv_tokens: torch.Tensor
    recv_weights: torch.Tensor
    works: tuple[dist.Work | None, dist.Work | None]


def _dispatch_plane_bytes(hidden: torch.Tensor, probabilities: torch.Tensor, capacity: int) -> tuple[int, int]:
    token_bytes = ((capacity * hidden.shape[1] * hidden.element_size() + 511) // 512) * 512
    weight_bytes = ((capacity * probabilities.element_size() + 511) // 512) * 512
    return token_bytes, weight_bytes


def allocate_bf16_dispatch(hidden: torch.Tensor, probabilities: torch.Tensor, max_recv_tokens: int) -> torch.Tensor:
    """Allocate aligned output planes on the stream that will consume them."""
    token_bytes, weight_bytes = _dispatch_plane_bytes(hidden, probabilities, max_recv_tokens)
    return torch.empty(token_bytes + weight_bytes, dtype=torch.uint8, device=hidden.device)


@torch.no_grad()
def finish_bf16_redispatch(pending: _PendingRedispatch, packed: torch.Tensor | None = None) -> torch.Tensor:
    """Wait for payload readiness and pack independent, 512-byte-aligned X/p planes."""
    for work in pending.works:
        if work is not None:
            work.wait()
    metadata = pending.metadata
    hidden, probabilities = pending.recv_tokens, pending.recv_weights
    max_recv_tokens, rows = metadata.max_recv_tokens, metadata.rows
    token_bytes, _ = _dispatch_plane_bytes(hidden, probabilities, max_recv_tokens)
    if packed is None:
        packed = allocate_bf16_dispatch(hidden, probabilities, max_recv_tokens)
    token_plane = packed[: max_recv_tokens * hidden.shape[1] * hidden.element_size()].view(hidden.dtype)
    torch.index_select(hidden, 0, metadata.recv_order, out=token_plane.view(max_recv_tokens, hidden.shape[1])[:rows])
    weight_plane = packed[token_bytes : token_bytes + max_recv_tokens * probabilities.element_size()]
    torch.index_select(probabilities, 0, metadata.recv_order, out=weight_plane.view(probabilities.dtype)[:rows])
    return packed


@torch.no_grad()
def rebuild_bf16_dispatch(
    hidden: torch.Tensor,
    probabilities: torch.Tensor,
    metadata: _RedispatchMetadata,
) -> torch.Tensor:
    """Synchronously exchange and restore BF16 X/p using an immutable prepared layout."""
    return finish_bf16_redispatch(start_bf16_redispatch(hidden, probabilities, metadata, asynchronous=False))


class _RedispatchCall:
    """Own one call's immutable source and optional asynchronous payloads."""

    def __init__(self, hidden, probabilities, metadata, stream=None, consumer_stream=None):
        self.hidden = hidden.detach().clone()
        self.probabilities = probabilities.detach().clone()
        self.metadata = metadata
        self.stream = stream
        self.consumer_stream = consumer_stream
        self.packed = None
        self.pending = None

    def prefetch(self, gradient):
        if self.pending is None:
            caller = torch.accelerator.current_stream()
            with torch.accelerator.stream(self.consumer_stream):
                self.packed = allocate_bf16_dispatch(self.hidden, self.probabilities, self.metadata.max_recv_tokens)
            with torch.profiler.record_function('MegaMoE.redispatch.start'), torch.accelerator.stream(self.stream):
                self.stream.wait_stream(caller)
                # This call owns sources until its consumer has waited for communication.
                self.pending = start_bf16_redispatch(self.hidden, self.probabilities, self.metadata)
        return gradient

    def rebuild(self):
        if self.pending is None:
            return rebuild_bf16_dispatch(self.hidden, self.probabilities, self.metadata)
        caller = torch.accelerator.current_stream()
        with torch.profiler.record_function('MegaMoE.redispatch.finish'), torch.accelerator.stream(self.stream):
            result = finish_bf16_redispatch(self.pending, self.packed)
        caller.wait_stream(self.stream)
        self.pending = None
        self.packed = None
        return result
