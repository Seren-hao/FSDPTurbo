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

from collections import Counter

import torch


class _StateBuffers:
    """Two persistent dtype-partitioned slots, reused after their D2H events."""

    def __init__(self) -> None:
        self.buffers: list[dict[torch.dtype, torch.Tensor]] = []
        self.empty_views: dict[torch.dtype, torch.Tensor] = {}
        self.d2h_events = [None, None]
        self.slot_by_state: dict[torch.Tensor, int] = {}
        self.next_slot = 0

    @property
    def allocated_bytes(self) -> int:
        return sum(buffer.nbytes for slot in self.buffers for buffer in slot.values())

    def prepare(self, chunks, cpu_states, budget_bytes: int, consumer_streams=()) -> None:
        # Each slot must fit the largest chunk for each dtype.
        capacities = Counter()
        for params, _ in chunks:
            sizes = Counter()
            for param in params:
                for state in cpu_states[param].values():
                    if state is not None:
                        sizes[state.dtype] += state.numel()
            capacities |= sizes

        if self.buffers:
            slot = self.buffers[0]
            if all(dtype in slot and slot[dtype].numel() >= count for dtype, count in capacities.items()):
                return
            self.close()
        needed_bytes = 2 * sum(count * dtype.itemsize for dtype, count in capacities.items())
        if needed_bytes > budget_bytes:
            raise RuntimeError(
                f"State buffer slots require {needed_bytes} bytes, exceeding the optimizer budget of {budget_bytes} bytes"
            )
        device = torch.accelerator.current_device_index()
        self.buffers = [
            {dtype: torch.empty(count, dtype=dtype, device=device) for dtype, count in capacities.items()}
            for _ in range(2)
        ]
        for slot in self.buffers:
            for buffer in slot.values():
                for stream in consumer_streams:
                    buffer.record_stream(stream)
        self.empty_views = {dtype: torch.empty(0, dtype=dtype, device=device) for dtype in capacities}

    def bind(self, h2d_copies, stream) -> None:
        """Bind the destinations of a nonempty H2D batch to the next available slot."""
        if not h2d_copies:
            return
        slot = self.next_slot
        if slot in self.slot_by_state.values():
            raise RuntimeError("State buffer slot reused before its update was offloaded")
        event = self.d2h_events[slot]
        if event is not None:
            stream.wait_event(event)

        offsets = Counter()
        for state, source in h2d_copies:
            dtype = source.dtype
            buffer = self.buffers[slot][dtype]
            state.set_(buffer.narrow(0, offsets[dtype], source.numel()).view(source.shape))
            offsets[dtype] += source.numel()
            self.slot_by_state[state] = slot
        self.next_slot = (slot + 1) % 2

    def release(self, dev_tensors, event) -> None:
        """Detach the D2H sources while keeping their slot alive until the copy completes."""
        for state in dev_tensors:
            slot = self.slot_by_state.pop(state)
            self.d2h_events[slot] = event
            state.set_(self.empty_views[state.dtype])

    def close(self) -> None:
        if self.slot_by_state:
            raise RuntimeError("Cannot release state buffers while an update owns a slot")
        for event in self.d2h_events:
            if event is not None:
                event.synchronize()
        self.d2h_events = [None, None]
        self.buffers.clear()
        self.empty_views.clear()
        self.next_slot = 0
