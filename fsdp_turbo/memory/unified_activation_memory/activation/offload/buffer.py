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
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import torch

from ...utils.state import ActivationUnavailable
from ...utils.constants import DEFAULT_HOST_SEGMENT_BYTES

_ALIGNMENT_BYTES = 512
_PENDING_POLL_LIMIT = 8


class PinnedCycleOverlapError(RuntimeError):
    """A new allocation cycle was requested while earlier allocations are live."""


@dataclass(eq=False)
class _PinnedSegment:
    # The complete pinned uint8 backing tensor, including alignment padding.
    tensor: torch.Tensor
    # Bytes skipped at the start of tensor to align the usable address to 512 B.
    prefix: int
    # True for a dedicated segment serving an oversized or alignment-constrained request.
    oversized: bool
    # End of the last allocation, in bytes relative to the aligned usable start.
    bump_ptr: int = 0
    # Number of allocations not yet logically released by their owners.
    live: int = 0
    # True when further bumps are blocked until all allocations and DMA complete.
    sealed: bool = False
    # DMA completion events retained from released allocations until reuse is safe.
    events: list[object] = field(default_factory=list)

    @property
    def capacity(self) -> int:
        """Return usable bytes after excluding the alignment prefix."""
        return self.tensor.numel() - self.prefix


class PinnedAllocation:
    """One contiguous slice whose release protects its asynchronous copies."""

    def __init__(self, pool: PinnedSegmentPool, segment: _PinnedSegment, start: int, size: int) -> None:
        """Bind the allocated byte range to its owning pool."""
        self._pool = pool
        self._segment: _PinnedSegment | None = segment
        self._released = False
        self._tensor: torch.Tensor | None = segment.tensor[segment.prefix + start : segment.prefix + start + size]

    @property
    def tensor(self) -> torch.Tensor:
        """Return the live allocation's byte view."""
        if self._tensor is None:
            raise RuntimeError("pinned allocation has been released")
        return self._tensor

    def release(self, events: Sequence[object] = ()) -> None:
        """Return this slice after its last logical use, retaining copy events."""
        self._pool.release(self, events)


class PinnedSegmentPool:
    """Bounded pinned byte segments, one forward/backward cycle at a time."""

    def __init__(self, max_bytes: int, segment_bytes: int = DEFAULT_HOST_SEGMENT_BYTES) -> None:
        """Create a pool with a fixed byte budget and ordinary segment size."""
        self.max_bytes = max_bytes
        self.segment_bytes = segment_bytes
        self._lock = threading.RLock()
        self._acquire_lock = threading.Lock()
        self._segments: list[_PinnedSegment] = []
        self._pending: deque[_PinnedSegment] = deque()
        self._free_regular: deque[_PinnedSegment] = deque()
        self._free_oversized: list[_PinnedSegment] = []
        self._current: _PinnedSegment | None = None
        self._cycle_open = False
        self._closed = False
        self._reserved_bytes = 0
        self._owned_bytes = 0
        self._alloc_count = 0
        self._reuse_count = 0
        self._budget_denied_count = 0
        self._max_request_bytes = 0

    def begin_cycle(self) -> None:
        """Begin a forward cycle, rejecting a previous live host payload."""
        with self._lock:
            if self._closed or self._cycle_open:
                raise RuntimeError("pinned pool is closed or its cycle is already open")
            if any(segment.live for segment in self._segments):
                raise PinnedCycleOverlapError("previous pinned pool cycle still has live allocations")
            self._cycle_open = True

    def seal_cycle(self) -> None:
        """Seal forward allocation; released segments wait for their DMA events."""
        with self._lock:
            if not self._cycle_open:
                return
            self._seal_current()
            self._cycle_open = False

    def acquire(self, nbytes: int) -> PinnedAllocation:
        """Allocate a contiguous pinned byte slice within the pool budget.

        Raises:
            ActivationUnavailable: The budget or pinned allocator is exhausted.
            RuntimeError: A forward cycle has not been opened.
        """
        if nbytes <= 0:
            raise ValueError("pinned allocations must contain at least one byte")
        # Only the active segment uses the metadata lock; growers and close() serialize.
        with self._lock:
            if self._closed or not self._cycle_open:
                raise RuntimeError("pinned pool has no open cycle")
            if nbytes <= self.segment_bytes and self._current is not None:
                allocation = self._try_acquire(self._current, nbytes)
                if allocation is not None:
                    self._max_request_bytes = max(self._max_request_bytes, nbytes)
                    return allocation
        with self._acquire_lock:
            with self._lock:
                if self._closed or not self._cycle_open:
                    raise RuntimeError("pinned pool has no open cycle")
                self._max_request_bytes = max(self._max_request_bytes, nbytes)
                self._poll_pending()
                oversized = nbytes > self.segment_bytes
                if not oversized and self._current is not None:
                    allocation = self._try_acquire(self._current, nbytes)
                    if allocation is not None:
                        return allocation
                    self._seal_current()
                if not oversized:
                    for _ in range(len(self._free_regular)):
                        segment = self._free_regular.popleft()
                        if segment.capacity >= nbytes:
                            segment.sealed = False
                            self._current = segment
                            self._reuse_count += 1
                            allocation = self._try_acquire(segment, nbytes)
                            assert allocation is not None
                            return allocation
                        self._free_regular.append(segment)
                    if self._free_regular:
                        oversized = True
                candidates = (
                    [segment for segment in self._free_oversized if segment.capacity >= nbytes] if oversized else []
                )
                if candidates:
                    segment = min(candidates, key=lambda item: item.capacity)
                    self._free_oversized.remove(segment)
                    segment.sealed = False
                    self._reuse_count += 1
                    allocation = self._try_acquire(segment, nbytes)
                    assert allocation is not None
                    segment.sealed = True
                    return allocation
                backing_bytes = (1 << (nbytes - 1).bit_length()) if oversized else self.segment_bytes
                if self._owned_bytes + self._reserved_bytes + backing_bytes > self.max_bytes:
                    self._budget_denied_count += 1
                    raise ActivationUnavailable("pinned segment budget exhausted")
                self._reserved_bytes += backing_bytes
            while True:
                try:
                    tensor = torch.empty(backing_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                except Exception as error:  # noqa: BLE001 - pinning is an optional resource
                    with self._lock:
                        self._reserved_bytes -= backing_bytes
                    raise ActivationUnavailable("pinned segment allocation failed") from error
                with self._lock:
                    self._reserved_bytes -= backing_bytes
                    if self._closed or not self._cycle_open:
                        raise RuntimeError("pinned pool cycle closed during allocation")
                    segment = _PinnedSegment(tensor, (-tensor.data_ptr()) % _ALIGNMENT_BYTES, oversized)
                    if segment.capacity >= nbytes:
                        self._segments.append(segment)
                        self._owned_bytes += backing_bytes
                        self._alloc_count += 1
                        allocation = self._try_acquire(segment, nbytes)
                        assert allocation is not None
                        if oversized:
                            segment.sealed = True
                        else:
                            self._current = segment
                        return allocation
                # Drop the failed backing without holding the metadata lock.
                del segment, tensor
                oversized = True
                backing_bytes = 1 << (nbytes + _ALIGNMENT_BYTES - 2).bit_length()
                with self._lock:
                    if self._closed or not self._cycle_open:
                        raise RuntimeError("pinned pool cycle closed during allocation")
                    if self._owned_bytes + self._reserved_bytes + backing_bytes > self.max_bytes:
                        self._budget_denied_count += 1
                        raise ActivationUnavailable("pinned segment budget exhausted after alignment")
                    self._reserved_bytes += backing_bytes

    def release(self, allocation: PinnedAllocation, events: Sequence[object] = ()) -> None:
        """Release an allocation and retain its DMA events until segment reuse."""
        with self._lock:
            if allocation._pool is not self or allocation._released:
                raise RuntimeError("invalid or already released pinned allocation")
            allocation._released = True
            segment = allocation._segment
            assert segment is not None
            allocation._segment = None
            allocation._tensor = None
            segment.live -= 1
            segment.events.extend(events)
            if segment.sealed and not segment.live:
                self._pending.append(segment)

    def stats(self) -> dict[str, int]:
        """Return pool-owned and in-flight backing bytes and reuse counts."""
        with self._lock:
            pending_bytes = sum(segment.tensor.numel() for segment in self._pending)
            free_bytes = sum(segment.tensor.numel() for segment in self._free_regular)
            free_bytes += sum(segment.tensor.numel() for segment in self._free_oversized)
            return {
                "max_bytes": self.max_bytes,
                "segment_bytes": self.segment_bytes,
                "owned_bytes": self._owned_bytes,
                "reserved_bytes": self._reserved_bytes,
                "active_bytes": self._owned_bytes - pending_bytes - free_bytes,
                "pending_bytes": pending_bytes,
                "free_bytes": free_bytes,
                "segment_count": len(self._segments),
                "pending_count": len(self._pending),
                "alloc_count": self._alloc_count,
                "reuse_count": self._reuse_count,
                "budget_denied_count": self._budget_denied_count,
                "max_request_bytes": self._max_request_bytes,
            }

    def close(self) -> None:
        """Close the pool once all allocations are released and DMA has completed."""
        with self._acquire_lock:
            with self._lock:
                if self._closed:
                    return
                if any(segment.live for segment in self._segments):
                    raise RuntimeError("cannot close pinned pool with live allocations")
                self._closed = True
                events = [event for segment in self._segments for event in segment.events]
            try:
                for event in events:
                    event.synchronize()  # type: ignore[attr-defined]
            except BaseException:
                with self._lock:
                    self._closed = False
                raise
            with self._lock:
                segments, self._segments = self._segments, []
                self._pending.clear()
                self._free_regular.clear()
                self._free_oversized.clear()
                self._current = None
                self._owned_bytes = 0
            del segments

    def _try_acquire(self, segment: _PinnedSegment, nbytes: int) -> PinnedAllocation | None:
        start = (segment.bump_ptr + _ALIGNMENT_BYTES - 1) // _ALIGNMENT_BYTES * _ALIGNMENT_BYTES
        if start + nbytes > segment.capacity:
            return None
        segment.bump_ptr = start + nbytes
        segment.live += 1
        return PinnedAllocation(self, segment, start, nbytes)

    def _seal_current(self) -> None:
        segment, self._current = self._current, None
        if segment is not None:
            segment.sealed = True
            if not segment.live:
                self._pending.append(segment)

    def _poll_pending(self) -> None:
        # Bound event polling on the allocation slow path.
        for _ in range(min(len(self._pending), _PENDING_POLL_LIMIT)):
            segment = self._pending.popleft()
            if events_ready(segment.events):
                segment.events.clear()
                segment.bump_ptr = 0
                if segment.oversized:
                    self._free_oversized.append(segment)
                else:
                    self._free_regular.append(segment)
            else:
                self._pending.append(segment)


def events_ready(events: Sequence[object]) -> bool:
    """Return whether every event completed; teardown failures count as busy."""
    for event in events:
        try:
            if not event.query():  # type: ignore[attr-defined]
                return False
        except Exception:  # noqa: BLE001 - cleanup paths must never raise
            return False
    return True


_retired_buffers: list[tuple[torch.Tensor, tuple[object, ...]]] = []
_retired_lock = threading.Lock()


def retire_buffer(tensor: torch.Tensor, events: Sequence[object]) -> None:
    """Keep a host buffer alive until the copies reading it complete."""
    with _retired_lock:
        _retired_buffers[:] = [item for item in _retired_buffers if not events_ready(item[1])]
        _retired_buffers.append((tensor, tuple(events)))


def clear_retired_buffers() -> None:
    """Drop retired host buffers after their copies land (teardown)."""
    with _retired_lock:
        retired, _retired_buffers[:] = list(_retired_buffers), []
    failed = []
    for tensor, events in retired:
        try:
            for event in events:
                event.synchronize()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - retain storage when DMA safety is unknown
            failed.append((tensor, events))
    if failed:
        with _retired_lock:
            _retired_buffers.extend(failed)
