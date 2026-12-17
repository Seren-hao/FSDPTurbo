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

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from ...utils.constants import SPAN_ALIGNMENT
from ...utils.data import TensorMeta
from ...utils.enums import TensorRole
from ...utils.state import ActivationUnavailable
from .base import view_span

if TYPE_CHECKING:
    from ..base import UnifiedActivation


# Storage primitives


def align_bytes(nbytes: int) -> int:
    """Round a byte count up to the host span alignment."""
    alignment = SPAN_ALIGNMENT
    return -(-nbytes // alignment) * alignment


def storage_span(
    tensor: torch.Tensor,
    byte_start: int,
    byte_end: int,
) -> torch.Tensor:
    """Return a flat uint8 view over ``[byte_start, byte_end)`` of a storage."""
    if byte_end == byte_start:
        return torch.empty(0, dtype=torch.uint8, device=tensor.device)
    payload = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    return payload.set_(
        tensor.untyped_storage(),
        byte_start,
        (byte_end - byte_start,),
        (1,),
    )


@dataclass(frozen=True)
class LayerDedupKey:
    """Identity of one physical storage."""

    device: torch.device
    data_ptr: int
    nbytes: int

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "LayerDedupKey":
        """Return the storage identity of ``tensor``."""
        storage = tensor.untyped_storage()
        return cls(tensor.device, storage.data_ptr(), int(storage.nbytes()))


@dataclass
class LayerDedupWindow:
    """Union byte window of one storage."""

    device: torch.device
    byte_start: int
    byte_end: int
    slab_offset: int = 0

    @property
    def nbytes(self) -> int:
        """Return the union window size."""
        return self.byte_end - self.byte_start


@dataclass(frozen=True)
class LayerDedupSource:
    """Storage window and the source tensor used by D2H."""

    window: LayerDedupWindow
    tensor: torch.Tensor


@dataclass(frozen=True)
class LayerDedupView:
    """Where one activation view is rebuilt inside its storage window."""

    meta: TensorMeta
    window_index: int
    window_offset: int
    role: TensorRole
    index: int


@dataclass
class LayerDedupPlan:
    """Storage sources and activation views for one layer."""

    sources: tuple[LayerDedupSource, ...]
    views: dict["UnifiedActivation", tuple[LayerDedupView, ...]]


@dataclass(frozen=True)
class _RecordedView:
    """Byte window of one recorded tensor."""

    activation: "UnifiedActivation"
    index: int
    meta: TensorMeta
    byte_start: int
    byte_end: int
    role: TensorRole


# Plan construction


def collect_layer_dedup(
    activations: Sequence["UnifiedActivation"],
) -> LayerDedupPlan:
    """Group one layer's saved tensors by storage.

    Raises:
        ActivationUnavailable: If a view escapes its storage or the window
            cannot be rebuilt with ``as_strided``.
    """
    recorded_views_by_key: dict[LayerDedupKey, list[_RecordedView]] = {}
    representatives: dict[LayerDedupKey, torch.Tensor] = {}
    for activation in activations:
        for item in activation.tensors:
            tensor = item.tensor
            meta = item.meta
            key = LayerDedupKey.from_tensor(tensor)
            min_offset, span = view_span(meta)
            itemsize = tensor.element_size()
            byte_start = (meta.storage_offset + min_offset) * itemsize
            byte_end = byte_start + span * itemsize
            if byte_start < 0 or byte_end > key.nbytes:
                raise ActivationUnavailable(
                    f"view span escapes storage: {activation.label!r} "
                    f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())} "
                    f"storage_offset={meta.storage_offset} "
                    f"span=[{byte_start}, {byte_end}) storage_nbytes={key.nbytes}"
                )
            recorded_views_by_key.setdefault(key, []).append(
                _RecordedView(activation, item.index, meta, byte_start, byte_end, item.role)
            )
            representatives.setdefault(key, tensor)

    sources: list[LayerDedupSource] = []
    views_by_activation: dict["UnifiedActivation", dict[int, LayerDedupView]] = {
        activation: {} for activation in activations
    }
    for key, recorded_views in recorded_views_by_key.items():
        window_start = _align_down(min(view.byte_start for view in recorded_views))
        # Cap the aligned end at the storage size.
        window_end = min(
            key.nbytes,
            align_bytes(max(view.byte_end for view in recorded_views)),
        )
        if not all((view.byte_start - window_start) % view.meta.dtype.itemsize == 0 for view in recorded_views):
            raise ActivationUnavailable(f"storage window is not dtype-aligned: {key}")
        window_index = len(sources)
        sources.append(
            LayerDedupSource(
                LayerDedupWindow(key.device, window_start, window_end),
                representatives[key],
            )
        )
        for view in recorded_views:
            views_by_activation[view.activation][view.index] = LayerDedupView(
                view.meta,
                window_index,
                view.byte_start - window_start,
                view.role,
                view.index,
            )

    _pack_slabs(sources)
    return LayerDedupPlan(
        tuple(sources),
        {
            activation: tuple(views[index] for index in sorted(views))
            for activation, views in views_by_activation.items()
        },
    )


# Offload selection


def select_layer_dedup_plan(
    plan: LayerDedupPlan,
    activations: Sequence["UnifiedActivation"],
) -> tuple[LayerDedupPlan, frozenset["UnifiedActivation"]]:
    """Return the offloadable sub-plan and its activations after applying min_bytes blocking."""
    if not any(activation.min_bytes > 0 for activation in activations):
        return plan, frozenset(activations)
    window_activations, activation_windows = _window_graph(plan)
    blocked_windows = _blocked_windows_by_min_bytes(
        plan,
        window_activations,
    )
    blocked_activations, blocked_windows = _propagate_blocking(
        window_activations,
        activation_windows,
        blocked_windows,
        activations,
    )
    if not blocked_activations:
        return plan, frozenset(activations)
    offloadable = frozenset(activation for activation in activations if activation not in blocked_activations)
    return _filter_plan(plan, blocked_windows, offloadable), offloadable


# View rebuild


def rebuild_layer_dedup_view(
    window: torch.Tensor,
    meta: TensorMeta,
    window_offset: int,
) -> torch.Tensor:
    """Rebuild one view over its storage window."""
    itemsize = meta.dtype.itemsize
    typed = window[: window.numel() // itemsize * itemsize].view(meta.dtype)
    min_offset, _span = view_span(meta)
    return typed.as_strided(
        meta.shape,
        meta.stride,
        typed.storage_offset() + window_offset // itemsize - min_offset,
    )


# Selection helpers


def _window_graph(
    plan: LayerDedupPlan,
) -> tuple[
    dict[int, set["UnifiedActivation"]],
    dict["UnifiedActivation", set[int]],
]:
    """Return the activation/window adjacency of one layer plan."""
    window_activations: dict[int, set["UnifiedActivation"]] = {}
    activation_windows: dict["UnifiedActivation", set[int]] = {}
    for activation, slots in plan.views.items():
        for slot in slots:
            window_activations.setdefault(slot.window_index, set()).add(activation)
            activation_windows.setdefault(activation, set()).add(slot.window_index)
    return window_activations, activation_windows


def _blocked_windows_by_min_bytes(
    plan: LayerDedupPlan,
    window_activations: dict[int, set["UnifiedActivation"]],
) -> set[int]:
    """Return storage windows below their activation size floor."""
    return {
        window_index
        for window_index, activations in window_activations.items()
        if plan.sources[window_index].window.nbytes < max(activation.min_bytes for activation in activations)
    }


def _propagate_blocking(
    window_activations: dict[int, set["UnifiedActivation"]],
    activation_windows: dict["UnifiedActivation", set[int]],
    blocked_windows: set[int],
    activations: Sequence["UnifiedActivation"],
) -> tuple[set["UnifiedActivation"], set[int]]:
    """Propagate blocked windows to activations and their other windows."""
    blocked_activations = {
        activation for activation in activations if not activation_windows.get(activation) and activation.min_bytes > 0
    }
    blocked_window_indexes = set(blocked_windows)
    pending_windows = deque(blocked_window_indexes)
    while pending_windows:
        window_index = pending_windows.popleft()
        for activation in window_activations.get(window_index, ()):
            if activation in blocked_activations:
                continue
            blocked_activations.add(activation)
            for other_window in activation_windows[activation]:
                if other_window not in blocked_window_indexes:
                    blocked_window_indexes.add(other_window)
                    pending_windows.append(other_window)
    return blocked_activations, blocked_window_indexes


def _filter_plan(
    plan: LayerDedupPlan,
    blocked_windows: set[int],
    offloadable: frozenset["UnifiedActivation"],
) -> LayerDedupPlan:
    """Drop blocked windows and remap the remaining view slots."""
    remaining = [window_index for window_index in range(len(plan.sources)) if window_index not in blocked_windows]
    remap = {old: new for new, old in enumerate(remaining)}
    sources = [
        LayerDedupSource(
            LayerDedupWindow(
                plan.sources[old].window.device,
                plan.sources[old].window.byte_start,
                plan.sources[old].window.byte_end,
            ),
            plan.sources[old].tensor,
        )
        for old in remaining
    ]
    _pack_slabs(sources)
    views = {
        activation: tuple(
            LayerDedupView(
                slot.meta,
                remap[slot.window_index],
                slot.window_offset,
                slot.role,
                slot.index,
            )
            for slot in plan.views.get(activation, ())
        )
        for activation in offloadable
    }
    return LayerDedupPlan(tuple(sources), views)


def _pack_slabs(sources: Sequence[LayerDedupSource]) -> None:
    """Assign aligned slab offsets per device."""
    cursors: dict[torch.device, int] = {}
    for source in sources:
        window = source.window
        offset = cursors.get(window.device, 0)
        window.slab_offset = offset
        cursors[window.device] = offset + align_bytes(window.nbytes)


def _align_down(offset: int) -> int:
    """Round a storage offset down to the span alignment."""
    alignment = SPAN_ALIGNMENT
    return offset // alignment * alignment
