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

"""Owner-local sparse gradients for host-resident vocabulary parameters."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch
from torch import distributed as dist

if TYPE_CHECKING:
    from collections.abc import Iterable


# A single CPU worker preserves collective order across vocabulary tables.
_replica_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vp-replicas")


class VocabRowGrad:
    """Accumulate row updates across microbatches until clipping or the optimizer consumes them.

    With a replica group, every replica must call ``pending`` in the same order:
    materializing the gradient sums newly accumulated rows across replicas.
    """

    def __init__(
        self,
        shape: torch.Size,
        group: dist.ProcessGroup | None,
        device_merge: bool,
        async_offload: bool,
        replica_group: dist.ProcessGroup | None = None,
        device_sort: bool = False,
    ) -> None:
        self.shape = shape
        self.group = group
        self.replica_group = replica_group
        self.device_sort = device_sort
        self._device_parts = []
        self.device_merge = device_merge
        self.async_offload = async_offload
        self._stream = None
        self._event = None
        self._parts = []
        self._pending = None
        self._replica_future = None
        self._reduced = False

    def add(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        """Append the gradient rows routed to this vocabulary owner."""
        self._reduced = False
        index_dtype = torch.int32 if self.shape[0] <= 2**31 else torch.int64
        ids = ids.detach().reshape(-1).to(index_dtype)
        values = values.detach().reshape(-1, self.shape[1])
        if self.device_merge:
            self._device_parts.append((ids, values))
            return
        if self.device_sort and ids.numel() > 1:
            order = ids.argsort()
            ids, values = ids[order], values.index_select(0, order)
        elif values.device.type == "cpu" and values.dtype == torch.float32:
            # A single CPU part can otherwise alias the caller's gradient during in-place clipping.
            values = values.clone()
        self._offload(ids, values)

    def _copy_stream(self):
        if self._stream is None:
            self._stream = torch.accelerator.Stream()
        return self._stream

    def _offload(self, ids, values):
        if not self.async_offload or ids.device.type == "cpu":
            self._parts.append((ids.cpu(), values.cpu()))
            return
        stream = self._copy_stream()
        stream.wait_stream(torch.accelerator.current_stream())
        with torch.accelerator.stream(stream):
            host_ids = torch.empty_like(ids, device="cpu", pin_memory=True)
            host_values = torch.empty_like(values, device="cpu", pin_memory=True)
            host_ids.copy_(ids, non_blocking=True)
            host_values.copy_(values, non_blocking=True)
            ids.record_stream(stream)
            values.record_stream(stream)
            self._event = stream.record_event()
        self._parts.append((host_ids, host_values))

    def _local_delta(self) -> torch.Tensor | None:
        """Finish local/device staging on the calling thread before CPU communication."""

        def concatenate(parts):
            if len(parts) == 1:
                return parts[0]
            ids, values = zip(*parts)
            return torch.cat(ids), torch.cat(values)

        if self._device_parts:
            rows, values = concatenate(self._device_parts)
            order = rows.argsort()
            rows, values = rows[order], values.index_select(0, order)
            keep = torch.ones_like(rows, dtype=torch.bool)
            keep[1:] = rows[1:] != rows[:-1]
            if bool(keep.all()):
                self._offload(rows, values)
            else:
                inverse = keep.long().cumsum(0) - 1
                # Keep the incoming dtype until the first sum, on device or on the host.
                values = values.float()
                merged = values.new_zeros((int(inverse[-1]) + 1, self.shape[1]))
                merged.index_add_(0, inverse, values)
                self._offload(rows[keep], merged)
            self._device_parts.clear()
        delta = None
        if self._parts:
            if self._event is not None:
                self._event.synchronize()
                self._event = None
            rows, values = concatenate(self._parts)
            sorted_unique = rows.numel() <= 1 or bool((rows[1:] > rows[:-1]).all())
            gradient = torch.sparse_coo_tensor(
                rows.long()[None],
                values.float(),
                self.shape,
                is_coalesced=sorted_unique,
            )
            delta = gradient.coalesce()
            self._parts.clear()
        return delta

    def start_replica_sync(self) -> None:
        """Called collectively after the last backward and before dense norm reduction."""
        if self.replica_group is not None and self._replica_future is None:
            self._reduced = False
            delta = self._local_delta()
            self._replica_future = _replica_worker.submit(self._sum_replicas, delta)

    def pending(self) -> torch.Tensor | None:
        """Merge any new rows, including contributions from otherwise idle replicas."""
        previous = self._pending
        # Only the collective after the last backward can be reused by step().
        # A mid-accumulation read cannot tell whether another replica will add rows.
        finalized = self._replica_future is not None or self.replica_group is None
        if self._replica_future is not None:
            future, self._replica_future = self._replica_future, None
            delta = future.result()
        else:
            delta = self._local_delta()
            if self.replica_group is not None:
                delta = self._sum_replicas(delta)
        if delta is not None:
            self._pending = delta if previous is None else (previous + delta).coalesce()
        self._reduced = finalized
        return self._pending

    def step_gradient(self) -> torch.Tensor | None:
        """Consume the final reduction once. Without clipping, all replicas must synchronize here."""
        if self._reduced:
            self._reduced = False
            return self._pending
        return self.pending()

    def scale(self, factor: float) -> None:
        """Scale only the active rows already included in the global norm."""
        if self._pending is not None:
            self._pending.values().mul_(factor)

    def _sum_replicas(self, delta):
        group = self.replica_group
        counts = torch.zeros(dist.get_world_size(group), dtype=torch.long)
        counts[dist.get_rank(group)] = 0 if delta is None else delta._nnz() + 1
        dist.all_reduce(counts, group=group)
        if not counts.any():
            return None
        counts = (counts - 1).clamp_min_(0)
        capacity = int(counts.max())
        if not capacity:
            return torch.sparse_coo_tensor(
                torch.empty((1, 0), dtype=torch.long), torch.empty((0, self.shape[1])), self.shape
            ).coalesce()
        ids = torch.zeros(capacity, dtype=torch.long)
        values = torch.zeros((capacity, self.shape[1]), dtype=torch.float32)
        if delta is not None:
            ids[: delta._nnz()].copy_(delta.indices()[0])
            values[: delta._nnz()].copy_(delta.values())
        all_ids = [torch.empty_like(ids) for _ in counts]
        all_values = [torch.empty_like(values) for _ in counts]
        dist.all_gather(all_ids, ids, group=group)
        dist.all_gather(all_values, values, group=group)
        sizes = counts.tolist()
        ids = torch.cat([part[:n] for part, n in zip(all_ids, sizes)])
        values = torch.cat([part[:n] for part, n in zip(all_values, sizes)])
        return torch.sparse_coo_tensor(ids[None], values, self.shape).coalesce()

    def clear(self) -> None:
        """Discard all gradients at the zero_grad boundary."""
        if self._replica_future is not None:
            self._replica_future.result()
            self._replica_future = None
        self._parts.clear()
        self._device_parts.clear()
        self._pending = None
        self._reduced = False


def add_vocab_grad_norm_stat(total: torch.Tensor, ledgers: "Iterable[VocabRowGrad]", norm_type: float) -> torch.Tensor:
    """Combine a running sum of p-th powers (or maximum for infinity) with the active vocabulary rows.

    All ranks must visit the same ledgers in order after starting replica synchronization.
    Reading pending rows completes the sync and caches them for the optimizer step.
    Return the combined statistic after one reduction per shard group, even on empty shards.
    """
    is_max = norm_type == torch.inf
    op = dist.ReduceOp.MAX if is_max else dist.ReduceOp.SUM
    grouped = defaultdict(lambda: torch.zeros((), dtype=torch.float32, device="cpu"))
    for ledger in ledgers:
        # Register the group before skipping empty shards.
        local = grouped[ledger.group]
        gradient = ledger.pending()
        if gradient is None or not gradient._nnz():
            continue
        rows = gradient.values()
        if is_max:
            grouped[ledger.group] = torch.maximum(local, rows.abs().amax())
        else:
            local += rows.norm(norm_type).pow(norm_type)

    for shard_group, local in grouped.items():
        local = local.to(total.device)
        dist.all_reduce(local, op=op, group=shard_group)
        total = torch.maximum(total, local) if is_max else total + local
    return total


class _HostLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, weight, ids, ledger, ready):
        ctx.ledger = ledger
        ctx.save_for_backward(ids)
        cpu_ids = ids.cpu()
        if ids.device.type == "cpu":
            return weight.index_select(0, cpu_ids)
        staging = torch.empty((ids.numel(), weight.shape[1]), dtype=weight.dtype, pin_memory=True)
        torch.index_select(weight, 0, cpu_ids, out=staging)
        if ready is None:
            return staging.to(ids.device, non_blocking=True)
        # The CPU gather is complete. Only the copy needs to precede the return exchange.
        stream = ledger._copy_stream()
        with torch.accelerator.stream(stream):
            rows = staging.to(ids.device, non_blocking=True)
            ready.append(stream.record_event())
        return rows

    @staticmethod
    def backward(ctx, gradient):
        (ids,) = ctx.saved_tensors
        ctx.ledger.add(ids, gradient)
        return None, None, None, None, None


def host_row_lookup(
    weight: torch.Tensor, ids: torch.Tensor, ledger: VocabRowGrad, *, ready: list[torch.Event] | None = None
) -> torch.Tensor:
    """Gather host rows and optionally append this prefetch's device copy event to ready."""
    anchor = torch.empty((), device=ids.device, requires_grad=torch.is_grad_enabled())
    return _HostLookup.apply(anchor, weight.detach(), ids, ledger, ready)
