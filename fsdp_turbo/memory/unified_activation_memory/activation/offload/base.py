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

from dataclasses import dataclass
from typing import Protocol, Sequence

import torch

from ...utils.data import TensorMeta


def view_span(meta: TensorMeta) -> tuple[int, int]:
    """Return ``(min_offset, span)`` in elements referenced by the view."""
    if 0 in meta.shape:
        return 0, 0
    min_off = 0
    max_off = 0
    for size, stride in zip(meta.shape, meta.stride):
        extent = (size - 1) * stride
        if extent >= 0:
            max_off += extent
        else:
            min_off += extent
    return min_off, max_off - min_off + 1


class LoadOperation(Protocol):
    """One in-flight host-to-device reload."""

    @property
    def events(self) -> tuple[object, ...]:
        """Events that must complete before the source buffers are released."""
        pass

    def result(self) -> tuple[torch.Tensor, ...]:
        """Order the consumer stream on the copy and return the tensors."""
        pass

    def retire(self) -> None:
        """Order allocator reuse of the destinations after the copy."""
        pass


@dataclass(frozen=True)
class CompletedLoadOperation:
    """A reload that finished synchronously (CPU / empty tensors)."""

    values: tuple[torch.Tensor, ...]

    @property
    def events(self) -> tuple[object, ...]:
        """Synchronous copies have no pending events."""
        return ()

    def result(self) -> tuple[torch.Tensor, ...]:
        """Return the already materialized tensors."""
        return self.values

    def retire(self) -> None:
        """Synchronous copies need no allocator ordering."""
        return


@dataclass(frozen=True)
class DeviceLoadOperation:
    """A reload copied on a dedicated device stream."""

    event: object
    values: tuple[torch.Tensor, ...]
    device: torch.device
    allocation_stream: object
    dependencies: tuple[object, ...] = ()

    @property
    def events(self) -> tuple[object, ...]:
        """Completion event of the copy."""
        return (self.event,)

    def result(self) -> tuple[torch.Tensor, ...]:
        """Order the consumer stream on the copy without blocking the host."""
        current = torch.accelerator.current_stream(self.device)
        current.wait_event(self.event)
        return self.values

    def retire(self) -> None:
        """Order allocator reuse of the destinations after the copy."""
        wait = getattr(self.allocation_stream, "wait_event", None)
        if wait is not None:
            wait(self.event)


def sync_copy_many(
    sources: Sequence[torch.Tensor],
    destinations: Sequence[torch.Tensor],
    *,
    values: Sequence[torch.Tensor] | None = None,
) -> CompletedLoadOperation:
    """Copy host tensors into device payloads on the current stream."""
    with torch.no_grad():
        for source, destination in zip(sources, destinations):
            destination.copy_(source)
    return CompletedLoadOperation(tuple(values) if values is not None else tuple(destinations))


def async_copy_many(
    sources: Sequence[torch.Tensor],
    destinations: Sequence[torch.Tensor],
    *,
    stream: torch.Stream,
    device: torch.device,
    wait_events: Sequence[object] = (),
    values: Sequence[torch.Tensor] | None = None,
) -> DeviceLoadOperation:
    """Copy pinned host tensors on ``stream`` asynchronously and record ordering events."""
    allocation_stream = torch.accelerator.current_stream(device)
    ready = torch.Event(device=device)
    ready.record(allocation_stream)

    with torch.no_grad(), stream:
        stream.wait_event(ready)
        for event in wait_events:
            if event is not None:
                stream.wait_event(event)  # type: ignore[arg-type]
        for source, destination in zip(sources, destinations):
            destination.copy_(source, non_blocking=True)
        completed = torch.Event(device=device)
        completed.record(stream)

    return DeviceLoadOperation(
        completed,
        tuple(values) if values is not None else tuple(destinations),
        device,
        allocation_stream,
        (ready, *wait_events),
    )
