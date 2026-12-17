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
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

# Maximum number of retained D2H chunks.
D2H_FIFO_CHUNKS = 6


@dataclass(frozen=True)
class _RetiredCopy:
    """A D2H copy and its source tensors."""

    tensors: tuple[torch.Tensor, ...]
    event: object
    allocation_stream: object


class D2HFifo:
    """Retain D2H source tensors until their copy completes."""

    def __init__(self, limit: int = D2H_FIFO_CHUNKS) -> None:
        """Create a FIFO retaining at most ``limit`` chunks."""
        self.limit = max(1, limit)
        self._lock = threading.Lock()
        self._pending: deque[_RetiredCopy] = deque()

    def retire(
        self,
        tensors: Sequence[torch.Tensor],
        event: object,
        allocation_stream: object,
    ) -> None:
        """Retain one copy's sources and release the oldest entry if needed."""
        entry = _RetiredCopy(tuple(tensors), event, allocation_stream)
        evicted: list[_RetiredCopy] = []
        with self._lock:
            self._pending.append(entry)
            while len(self._pending) > self.limit:
                evicted.append(self._pending.popleft())
        if evicted:
            self._drain(evicted, synchronize=False)

    def release_all(self) -> None:
        """Release every retained entry."""
        with self._lock:
            pending = self._pending
            self._pending = deque()
        self._drain(pending, synchronize=False)

    def clear(self) -> None:
        """Synchronize pending copies and drop their sources."""
        with self._lock:
            pending = self._pending
            self._pending = deque()
        self._drain(pending, synchronize=True)

    def _drain(self, entries: Iterable[_RetiredCopy], *, synchronize: bool) -> None:
        """Keep failed and unprocessed sources available for a later retry."""
        pending = deque(entries)
        while pending:
            entry = pending[0]
            try:
                if synchronize:
                    entry.event.synchronize()  # type: ignore[attr-defined]
                else:
                    self._release(entry)
            except BaseException:
                with self._lock:
                    self._pending.extendleft(reversed(pending))
                raise
            pending.popleft()

    @staticmethod
    def _release(entry: _RetiredCopy) -> None:
        """Wait for the copy on its allocation stream, then drop the sources."""
        wait = getattr(entry.allocation_stream, "wait_event", None)
        if wait is not None:
            wait(entry.event)


_d2h_fifo = D2HFifo()


def retire_d2h_sources(
    tensors: Sequence[torch.Tensor],
    event: object,
    allocation_stream: object,
) -> None:
    """Retain the device sources of one submitted D2H copy."""
    _d2h_fifo.retire(tensors, event, allocation_stream)


def release_d2h_sources() -> None:
    """Release every retained D2H source."""
    _d2h_fifo.release_all()


def clear_d2h_sources() -> None:
    """Synchronize pending D2H copies and drop their sources."""
    _d2h_fifo.clear()
