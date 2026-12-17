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

from __future__ import annotations

import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal, Sequence, cast

import torch

from ...utils.enums import ActivationStrategy
from ...utils.data import ActivationTensor
from ...utils.state import ActivationUnavailable
from ..base import StrategySpec, UnifiedActivation, register_strategy
from .base import (
    LoadOperation,
    async_copy_many,
    sync_copy_many,
)
from .buffer import PinnedAllocation, PinnedCycleOverlapError, PinnedSegmentPool, retire_buffer
from .d2h_fifo import clear_d2h_sources, release_d2h_sources, retire_d2h_sources
from .layer_dedup import (
    LayerDedupPlan,
    LayerDedupWindow,
    LayerDedupView,
    align_bytes,
    collect_layer_dedup,
    rebuild_layer_dedup_view,
    select_layer_dedup_plan,
    storage_span,
)

_failed_copies: list["_FailedD2HCopy"] = []
_failed_copy_lock = threading.Lock()

if TYPE_CHECKING:
    from ..base import ActivationBlueprint, StrategyContext


# Host offload payloads


@dataclass
class HostBuffer:
    """Host bytes and the pool handle owning them, if pinned."""

    tensor: torch.Tensor
    allocation: PinnedAllocation | None = None

    def release(self, events: Sequence[object] = ()) -> None:
        """Retain in-flight copies before returning the backing memory."""
        if self.allocation is not None:
            self.allocation.release(events)
        elif events:
            retire_buffer(self.tensor, events)


class _FailedD2HCopy:
    """Keep both sides of an unsuccessful submission alive until DMA is safe."""

    def __init__(
        self,
        events: Sequence[object],
        streams: Sequence[torch.Stream],
        buffers: Sequence[HostBuffer],
        sources: Sequence[torch.Tensor],
    ) -> None:
        self._events = tuple(events)
        self._streams = tuple(streams)
        self._buffers = tuple(buffers)
        self._sources = tuple(sources)
        self._complete = False

    def query(self) -> bool:
        """Check recorded events without blocking; unknown streams stay pending."""
        if self._complete:
            return True
        if self._streams:
            return False
        try:
            if not all(event.query() for event in self._events):  # type: ignore[attr-defined]
                return False
        except Exception:  # noqa: BLE001 - unknown completion must remain pending
            return False
        self._complete = True
        self._sources = ()
        self._buffers = ()
        return True

    def synchronize(self) -> None:
        """Retry completion and retain both sides if any wait fails."""
        if self._complete:
            return
        for event in self._events:
            event.synchronize()  # type: ignore[attr-defined]
        for stream in self._streams:
            stream.synchronize()
        self._complete = True
        self._sources = ()
        self._buffers = ()


def _reap_failed_copies(*, wait: bool) -> None:
    """Drop completed records; retain all records when a retry fails."""
    with _failed_copy_lock:
        remaining = []
        failure: Exception | None = None
        for copy in _failed_copies:
            try:
                if wait:
                    copy.synchronize()
                if not copy.query():
                    remaining.append(copy)
            except Exception as error:  # noqa: BLE001 - retain all unsafe records
                remaining.append(copy)
                if failure is None:
                    failure = error
        _failed_copies[:] = remaining
    if failure is not None:
        raise failure


class _IncompleteHostCopy:
    """Keep reload destinations or their operations alive after a partial failure."""

    def __init__(
        self,
        devices: Sequence[torch.device],
        destinations: Sequence[torch.Tensor | LoadOperation],
    ) -> None:
        """Retain allocations directly or through loads until submitted copies finish."""
        self._devices = tuple(devices)
        self._destinations = tuple(destinations)

    def query(self) -> bool:
        """Do not reuse the source until teardown synchronizes the devices."""
        return False

    def synchronize(self) -> None:
        """Wait for all possibly submitted copies before dropping destinations."""
        for device in self._devices:
            torch.accelerator.synchronize(device)
        self._destinations = ()


class HostOffloadRuntime:
    """Own Host allocation cycles and shared copy-stream resources."""

    _streams: ClassVar[dict[tuple[str, str, int], torch.Stream]] = {}
    _stream_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, pool: PinnedSegmentPool | None, chunk_bytes: int | None = None) -> None:
        """Take ownership of a configured pool, or disable Host allocation."""
        self._pool = pool
        self.chunk_bytes = chunk_bytes

    @classmethod
    def stream(cls, device: torch.device, direction: Literal["d2h", "h2d", "demand_h2d"]) -> torch.Stream:
        """Return the shared stream for one device and copy direction."""
        key = (direction, device.type, 0 if device.index is None else device.index)
        with cls._stream_lock:
            stream = cls._streams.get(key)
            if stream is None:
                stream = torch.Stream(device=device)
                cls._streams[key] = stream
        return stream

    @classmethod
    def shutdown(cls) -> None:
        """Release process-level D2H source references."""
        clear_d2h_sources()

    def release_sources(self) -> None:
        """Release shared D2H source references with allocation-stream ordering."""
        release_d2h_sources()

    @classmethod
    def create(cls, max_bytes: int | None, segment_bytes: int, chunk_bytes: int | None = None) -> HostOffloadRuntime:
        """Build Host resources from the validated pool configuration."""
        pool = None if max_bytes is None else PinnedSegmentPool(max_bytes, segment_bytes)
        return cls(pool, chunk_bytes)

    def require_pool(self) -> None:
        """Reject Host strategies when no pinned pool budget was supplied."""
        if self._pool is None:
            raise ValueError("Host offload requires config.host.pinned_pool.max_bytes")

    def begin_cycle(self) -> None:
        """Start one forward allocation cycle if Host resources are configured."""
        if _failed_copies:
            _reap_failed_copies(wait=False)
        if self._pool is not None:
            try:
                self._pool.begin_cycle()
            except PinnedCycleOverlapError as error:
                raise RuntimeError(
                    "Host offload does not support overlapping forward executions: "
                    "the previous forward still has live pinned activations. "
                    "Complete its backward and release those activations before starting another forward."
                ) from error

    def seal_cycle(self) -> None:
        """Finish allocating for the current forward cycle."""
        if self._pool is not None:
            self._pool.seal_cycle()

    def acquire(self, nbytes: int, *, allow_pageable: bool) -> HostBuffer:
        """Acquire Host storage after ``require_pool``, with optional pageable fallback."""
        if nbytes:
            try:
                allocation = cast(PinnedSegmentPool, self._pool).acquire(nbytes)
                return HostBuffer(allocation.tensor, allocation)
            except ActivationUnavailable:
                if not allow_pageable:
                    raise
        try:
            return HostBuffer(torch.empty(nbytes, dtype=torch.uint8, device="cpu"))
        except Exception as error:  # noqa: BLE001 - retain activation when host memory is unavailable
            raise ActivationUnavailable("pageable host allocation failed") from error

    def stats(self) -> dict[str, int]:
        """Return the owned pool's counters, or an empty mapping if absent."""
        return {} if self._pool is None else self._pool.stats()

    def close(self) -> None:
        """Close the owned pool after its Host allocations are released."""
        with ExitStack() as cleanup:
            if self._pool is not None:
                cleanup.callback(self._pool.close)
            cleanup.callback(_reap_failed_copies, wait=True)
            cleanup.callback(clear_d2h_sources)


def _release_after_failed_copy(
    buffers: Sequence[HostBuffer],
    started: Sequence[tuple[torch.device, torch.Stream]],
    sources: Sequence[torch.Tensor],
) -> None:
    """Retire failed copies using stream events or a retryable quarantine."""
    events: list[object] = []
    unknown_streams: list[torch.Stream] = []
    for device, stream in started:
        try:
            event = torch.Event(device=device)
            event.record(stream)
            events.append(event)
        except Exception:  # noqa: BLE001 - try synchronizing the same stream
            try:
                stream.synchronize()
            except Exception:  # noqa: BLE001 - preserve both sides until retry
                unknown_streams.append(stream)
    if events or unknown_streams:
        copy = _FailedD2HCopy(events, unknown_streams, buffers, sources)
        # Survive manager loss while DMA completion is unknown.
        with _failed_copy_lock:
            _failed_copies.append(copy)
        events = [copy]
    for buffer in buffers:
        buffer.release(events)


@dataclass(eq=False)
class LayerDedupBatch:
    """One pinned slab per device shared by one layer group."""

    buffers: dict[torch.device, HostBuffer]
    windows: tuple[LayerDedupWindow, ...]
    store_events: dict[torch.device, tuple[object, ...]]
    loads: dict[torch.device, "LoadOperation"] = field(default_factory=dict)
    retired_load_events: list[object] = field(default_factory=list)
    slabs: dict[torch.device, torch.Tensor] = field(default_factory=dict)
    ready: set[torch.device] = field(default_factory=set)
    refs: int = 0

    def prefetch(self, device: torch.device) -> None:
        """Submit the H2D reload of one slab on the prefetch stream."""
        if device not in self.loads:
            try:
                self._submit(device, demand=False)
            except BaseException:
                self._discard_load(device)
                raise

    def load(
        self,
        device: torch.device,
        *,
        demand: bool = True,
    ) -> torch.Tensor:
        """Return the reloaded slab, retrying a failed prefetch on demand."""
        operation = self.loads.get(device)
        if operation is None:
            operation = self._submit(device, demand=demand)
        if device not in self.ready:
            try:
                operation.result()
            except BaseException:
                self._discard_load(device)
                operation = self._submit(device, demand=True)
                operation.result()
            self.ready.add(device)
        return self.slabs[device]

    def _discard_load(self, device: torch.device) -> None:
        """Drop one failed load so the demand path can retry it."""
        operation = self.loads.pop(device, None)
        self.slabs.pop(device, None)
        self.ready.discard(device)
        if operation is not None:
            self.retired_load_events.extend(operation.events)
            try:
                operation.retire()
            except Exception:  # noqa: BLE001  # nosec B110
                pass

    def _device_windows(
        self,
        device: torch.device,
    ) -> tuple[LayerDedupWindow, ...]:
        """Return the non-empty windows belonging to one device."""
        return tuple(window for window in self.windows if window.device == device and window.nbytes)

    @staticmethod
    def _slab_nbytes(windows: Sequence[LayerDedupWindow]) -> int:
        """Return the slab size needed for the given windows."""
        return max(
            (window.slab_offset + window.nbytes for window in windows),
            default=0,
        )

    def _submit(self, device: torch.device, *, demand: bool) -> "LoadOperation":
        """Reload the occupied slab prefix with one contiguous copy."""
        entry = self.buffers[device]
        windows = self._device_windows(device)
        slab = torch.empty(
            self._slab_nbytes(windows),
            dtype=torch.uint8,
            device=device,
        )
        sources = (entry.tensor[: slab.numel()],)
        destinations = (slab,)
        if device.type == "cpu":
            operation: LoadOperation = sync_copy_many(
                sources,
                destinations,
                values=(slab,),
            )
        else:
            try:
                operation = async_copy_many(
                    sources,
                    destinations,
                    stream=HostOffloadRuntime.stream(device, "demand_h2d" if demand else "h2d"),
                    device=device,
                    wait_events=self.store_events.get(device, ()),
                    values=(slab,),
                )
            except BaseException:
                self.retired_load_events.append(_IncompleteHostCopy((device,), (slab,)))
                raise
        self.slabs[device] = slab
        self.loads[device] = operation
        return operation

    def release(self) -> None:
        """Release the shared buffers after the last slot and its copies."""
        self.refs -= 1
        if self.refs > 0:
            return
        events = list(self.retired_load_events)
        events.extend(event for group in self.store_events.values() for event in group)
        for operation in self.loads.values():
            operation.retire()
            events.extend(operation.events)
        for buffer in self.buffers.values():
            buffer.release(events)
        self.buffers.clear()
        self.retired_load_events.clear()
        self.slabs.clear()
        self.loads.clear()
        self.ready.clear()


@dataclass(frozen=True)
class LayerDedupSlot:
    """One activation's view slots inside a shared pinned slab."""

    batch: LayerDedupBatch
    views: tuple[LayerDedupView, ...]

    def prefetch(self) -> None:
        """Submit the shared batch on the prefetch stream."""
        for device in {self.batch.windows[view.window_index].device for view in self.views}:
            self.batch.prefetch(device)

    def restore(self) -> list[ActivationTensor]:
        """Load the batch and rebuild this activation's original tensor records."""
        slabs: dict[torch.device, torch.Tensor] = {}
        values: list[ActivationTensor] = []
        for view in self.views:
            window = self.batch.windows[view.window_index]
            slab = slabs.get(window.device)
            if slab is None:
                slab = self.batch.load(window.device)
                slabs[window.device] = slab
            storage = slab[window.slab_offset : window.slab_offset + window.nbytes]
            values.append(
                ActivationTensor(
                    rebuild_layer_dedup_view(storage, view.meta, view.window_offset),
                    view.meta,
                    view.role,
                    view.index,
                )
            )
        return values

    def release(self) -> None:
        """Release this slot's reference to the shared batch."""
        self.batch.release()


# Host offload strategy


class UnifiedActivationOffloadHost(UnifiedActivation):
    """Offload tensors to pinned host memory with asynchronous copies and optional pageable fallback."""

    strategy = ActivationStrategy.OFFLOAD_HOST
    _payload: LayerDedupSlot | None

    def __init__(
        self,
        module_path: str,
        *,
        host_runtime: HostOffloadRuntime,
        allow_pageable_offload: bool = False,
        **kwargs: object,
    ) -> None:
        """Configure the pageable fallback."""
        super().__init__(module_path, **kwargs)  # type: ignore[arg-type]
        host_runtime.require_pool()
        self.allow_pageable_offload = allow_pageable_offload
        self._host_runtime = host_runtime

    def _store(self) -> LayerDedupSlot:
        """Store a single activation through the shared batch path."""
        plan = collect_layer_dedup((self,))
        plan, offloadable = select_layer_dedup_plan(plan, (self,))
        if self not in offloadable:
            raise ActivationUnavailable("activation does not reach the storage size floor")
        return _store_layer_dedup_plan(plan, (self,))[0]


def _copy_into(
    device: torch.device,
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    pending: Sequence[object],
    started: list[tuple[torch.device, torch.Stream]] | None = None,
) -> tuple[object, ...]:
    """Copy device spans into host destinations and return their completion events."""
    if device.type == "cpu" or all(source.numel() == 0 for source, _destination in pairs):
        if pending and device.type != "cpu":
            current = torch.accelerator.current_stream(device)
            for event in pending:
                current.wait_event(event)
        with torch.no_grad():
            for source, destination in pairs:
                destination.copy_(source)
        return ()
    allocation_stream = torch.accelerator.current_stream(device)
    produced = torch.Event(device=device)
    produced.record(allocation_stream)
    stream = HostOffloadRuntime.stream(device, "d2h")
    if started is not None:
        started.append((device, stream))
    with torch.no_grad(), stream:
        stream.wait_event(produced)
        for event in pending:
            stream.wait_event(event)
        for source, destination in pairs:
            destination.copy_(source, non_blocking=True)
        completed = torch.Event(device=device)
        completed.record(stream)
    # Retain the sources until the copy completes.
    retire_d2h_sources(
        [source for source, _destination in pairs],
        completed,
        allocation_stream,
    )
    return (completed,)


# LayerDedup group discard


def _acquire_layer_dedup_buffers(
    plan: LayerDedupPlan,
    host_runtime: HostOffloadRuntime,
    *,
    allow_pageable: bool,
) -> dict[torch.device, HostBuffer]:
    """Acquire one host slab per device for a LayerDedup plan."""
    sizes: dict[torch.device, int] = {}
    for source in plan.sources:
        window = source.window
        sizes[window.device] = sizes.get(window.device, 0) + align_bytes(window.nbytes)
    buffers: dict[torch.device, HostBuffer] = {}
    try:
        for device, total in sizes.items():
            buffers[device] = host_runtime.acquire(total, allow_pageable=allow_pageable)
    except BaseException:
        for entry in buffers.values():
            entry.release()
        raise
    return buffers


def _copy_layer_dedup_windows(
    plan: LayerDedupPlan,
    buffers: dict[torch.device, HostBuffer],
    started: list[tuple[torch.device, torch.Stream]],
) -> dict[torch.device, tuple[object, ...]]:
    """Submit D2H copies for every storage window and return their events."""
    copies: dict[
        torch.device,
        list[tuple[torch.Tensor, torch.Tensor]],
    ] = {}
    for source in plan.sources:
        window = source.window
        if not window.nbytes:
            continue
        copies.setdefault(window.device, []).append(
            (
                storage_span(
                    source.tensor,
                    window.byte_start,
                    window.byte_end,
                ),
                buffers[window.device].tensor[window.slab_offset : window.slab_offset + window.nbytes],
            )
        )
    store_events: dict[torch.device, tuple[object, ...]] = {}
    for device, pairs in copies.items():
        store_events[device] = _copy_into(device, pairs, (), started)
    return store_events


def _store_layer_dedup_plan(
    plan: LayerDedupPlan,
    offloadable: Sequence[UnifiedActivationOffloadHost],
) -> list[LayerDedupSlot]:
    """Store one layer plan in pinned slabs and return activation payloads."""
    buffers = _acquire_layer_dedup_buffers(
        plan,
        offloadable[0]._host_runtime,
        allow_pageable=all(activation.allow_pageable_offload for activation in offloadable),
    )
    started: list[tuple[torch.device, torch.Stream]] = []
    try:
        store_events = _copy_layer_dedup_windows(plan, buffers, started)
        batch = LayerDedupBatch(
            buffers=buffers,
            windows=tuple(source.window for source in plan.sources),
            store_events=store_events,
            refs=len(offloadable),
        )
        return [LayerDedupSlot(batch, plan.views[activation]) for activation in offloadable]
    except BaseException:
        _release_after_failed_copy(
            tuple(buffers.values()),
            started,
            tuple(source.tensor for source in plan.sources),
        )
        raise


def _discard_layer_dedup_group(
    group: Sequence[UnifiedActivationOffloadHost],
    offloadable: Sequence[UnifiedActivationOffloadHost],
    plan: LayerDedupPlan,
) -> list[bool]:
    """Run begin/store/commit for the offloadable part of one host group."""
    for activation in offloadable:
        activation.begin_discard()
    try:
        payloads = _store_layer_dedup_plan(plan, offloadable)
    except ActivationUnavailable:
        for activation in offloadable:
            activation.abort_discard()
        return [False] * len(group)
    except BaseException:
        for activation in offloadable:
            activation.fail_discard()
        raise
    for activation, payload in zip(offloadable, payloads):
        activation.commit_discard(payload)
    offloadable_set = set(offloadable)
    return [activation in offloadable_set for activation in group]


def discard_layer_dedup_group(
    activations: Sequence[UnifiedActivation],
    layer_id: str,
) -> list[bool]:
    """Offload one layer chunk through one pinned slab per device."""
    del layer_id  # Required by the generic group-discard callback signature.
    if not activations:
        return []
    group = cast(Sequence[UnifiedActivationOffloadHost], activations)
    groups = ([activation] for activation in group) if group[0]._host_runtime.chunk_bytes == 0 else (group,)
    results: list[bool] = []
    for current in groups:
        try:
            plan = collect_layer_dedup(current)
        except ActivationUnavailable:
            results.extend([False] * len(current))
            continue
        plan, offloadable_set = select_layer_dedup_plan(plan, current)
        offloadable = [activation for activation in current if activation in offloadable_set]
        if offloadable:
            results.extend(_discard_layer_dedup_group(current, offloadable, plan))
        else:
            results.extend([False] * len(current))
    return results


def _build_host(
    context: StrategyContext,
    module_path: str,
    blueprint: ActivationBlueprint,
) -> UnifiedActivationOffloadHost:
    """Build a host offload activation."""
    return UnifiedActivationOffloadHost(
        module_path,
        host_runtime=context.host_offload,
        allow_pageable_offload=context.allow_pageable_offload,
        **blueprint.activation_kwargs(),
    )


register_strategy(
    ActivationStrategy.OFFLOAD_HOST,
    StrategySpec(
        builder=_build_host,
        prefetchable=True,
        discard_group=discard_layer_dedup_group,
    ),
)
