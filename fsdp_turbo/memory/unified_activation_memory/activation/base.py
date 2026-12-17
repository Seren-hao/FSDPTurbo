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
from typing import TYPE_CHECKING, Callable, Literal, Protocol, Sequence

import torch

from ..utils.data import ActivationTensor, TensorMeta
from ..utils.enums import (
    ActivationState,
    ActivationStrategy,
    DiscardTiming,
    TensorRole,
)
from ..utils.state import (
    ActivationStateError,
    ActivationUnavailable,
    RELEASABLE_STATES,
    validate_transition,
)

if TYPE_CHECKING:
    from .offload.host import HostOffloadRuntime


class ActivationPayload(Protocol):
    """An offloaded activation's storage and restore operations."""

    def prefetch(self) -> None:
        """Submit an asynchronous restore."""

    def restore(self) -> list[ActivationTensor]:
        """Restore the original tensor records."""

    def release(self) -> None:
        """Release this activation's share of the storage."""


class UnifiedActivation:
    """Own an activation's state, resident tensors and optional offloaded payload."""

    strategy: ActivationStrategy

    def __init__(
        self,
        module_path: str,
        tensors: Sequence[ActivationTensor] = (),
        *,
        layer_id: str | None = None,
        discard_timing: DiscardTiming = DiscardTiming.LAYER_END,
        min_bytes: int = 0,
        prefetchable: bool = False,
        is_checkpoint_dependency: bool = False,
    ) -> None:
        """Initialize one activation unit with optional schedule metadata."""
        self.module_path = module_path
        self._tensors: list[ActivationTensor] = list(tensors)
        self._payload: ActivationPayload | None = None
        self.layer_id = layer_id or module_path
        self.discard_timing = discard_timing
        self.min_bytes = min_bytes
        self.prefetchable = prefetchable
        self.is_checkpoint_dependency = is_checkpoint_dependency
        self.state = ActivationState.RESIDENT if self._tensors else ActivationState.CAPTURING
        self.ref_count = 0

    @property
    def label(self) -> str:
        """Human-readable identity used by diagnostics and errors."""
        return self.module_path

    @property
    def tensors(self) -> tuple[ActivationTensor, ...]:
        """Recorded tensors in capture order."""
        return tuple(self._tensors)

    @property
    def tensor_values(self) -> tuple[torch.Tensor, ...]:
        """Raw tensors in capture order."""
        return tuple(item.tensor for item in self._tensors)

    @property
    def payload_nbytes(self) -> int:
        """Return the total byte size of the recorded tensors."""
        return sum(item.meta.nbytes for item in self._tensors)

    def append(self, tensor: torch.Tensor, role: TensorRole) -> int:
        """Append a tensor while capturing and return its slot index."""
        if self.state is not ActivationState.CAPTURING:
            raise ActivationStateError(self.label, self.state, "append")
        index = len(self._tensors)
        self._tensors.append(ActivationTensor(tensor, TensorMeta.from_tensor(tensor), role, index))
        return index

    def seal(self) -> None:
        """Freeze the tensor set and enter ``RESIDENT``."""
        if self.state is not ActivationState.CAPTURING:
            raise ActivationStateError(self.label, self.state, "seal")
        self._transition(ActivationState.RESIDENT)

    def discard(self) -> bool:
        """Offload or drop the payload; return False when the strategy declines."""
        if self.state is ActivationState.DISCARDED:
            return True
        if self.state is not ActivationState.RESIDENT:
            raise ActivationStateError(self.label, self.state, "discard")
        self._transition(ActivationState.DISCARDING)
        try:
            self.commit_discard(self._store())
        except ActivationUnavailable:
            self._transition(ActivationState.RESIDENT)
            return False
        except BaseException:
            self._transition(ActivationState.FAILED)
            raise
        return True

    def begin_discard(self) -> None:
        """Enter ``DISCARDING`` before a strategy stores a whole group."""
        self._transition(ActivationState.DISCARDING)

    def commit_discard(self, payload: ActivationPayload) -> None:
        """Attach stored data and release the resident tensor references."""
        self._payload = payload
        self._tensors.clear()
        self._transition(ActivationState.DISCARDED)

    def abort_discard(self) -> None:
        """Keep resident data when storage declines a grouped offload."""
        self._transition(ActivationState.RESIDENT)

    def fail_discard(self) -> None:
        """Mark a grouped discard as failed after an unexpected error."""
        if self.state is ActivationState.DISCARDING:
            self._transition(ActivationState.FAILED)

    def prefetch(self) -> bool:
        """Start an asynchronous restore without consuming it."""
        if self.state is not ActivationState.DISCARDED:
            return False
        self._transition(ActivationState.PREFETCHING)
        try:
            if self._payload is not None:
                self._payload.prefetch()
        except BaseException:
            self._transition(ActivationState.DISCARDED)
            return False
        return True

    def recuperate(self) -> tuple[torch.Tensor, ...]:
        """Restore/recompute tensors and return them."""
        if self.state is ActivationState.RESIDENT:
            return self.tensor_values
        if self.state not in (
            ActivationState.DISCARDED,
            ActivationState.PREFETCHING,
        ):
            raise ActivationStateError(self.label, self.state, "recuperate")
        self._transition(ActivationState.RECUPERATING)
        try:
            self._tensors = self._payload.restore()
            self._payload.release()
            self._payload = None
        except BaseException:
            self._transition(ActivationState.FAILED)
            raise
        self._transition(ActivationState.RESIDENT)
        return self.tensor_values

    def release(self) -> None:
        """Release every resource held by this activation (idempotent)."""
        if self.state is ActivationState.RELEASED:
            return
        if self._payload is not None:
            self._payload.release()
            self._payload = None
        self._tensors.clear()
        self._transition(ActivationState.RELEASED)

    def try_release(self) -> Literal["released", "referenced", "pending"]:
        """Release an unreferenced activation when its state permits it."""
        if self.state is ActivationState.RELEASED:
            return "released"
        if self.ref_count:
            return "referenced"
        if self.state not in RELEASABLE_STATES:
            return "pending"
        self.release()
        return "released"

    def add_ref(self) -> None:
        """Register one additional saved-tensor token."""
        self.ref_count += 1

    def drop_ref(self) -> None:
        """Decrement the reference count."""
        self.ref_count = max(0, self.ref_count - 1)

    def _transition(self, new_state: ActivationState) -> None:
        """Validate and apply one state transition."""
        if new_state is self.state:
            return
        validate_transition(self.state, new_state, self.label)
        self.state = new_state

    def _store(self) -> ActivationPayload:
        """Create an offloaded payload in a storage-specific subclass."""
        raise NotImplementedError("activation does not support offload")


StrategyBuilder = Callable[
    [
        "StrategyContext",
        str,
        "ActivationBlueprint",
    ],
    UnifiedActivation,
]
DiscardGroup = Callable[[Sequence[UnifiedActivation], str], Sequence[bool]]


@dataclass(frozen=True)
class StrategyContext:
    """Host runtime dependencies shared by activation builders."""

    host_offload: "HostOffloadRuntime"
    allow_pageable_offload: bool = False


@dataclass(frozen=True)
class StrategySpec:
    """Registered behaviour of one activation strategy.

    Attributes:
        builder: Creates a managed activation; None keeps tensors resident without one.
        prefetchable: The strategy supports speculative restore during backward.
        discard_group: Optional ``(activations, layer_id) -> results`` batch
            store; strategies that can share one buffer/file across a layer.
    """

    builder: StrategyBuilder | None = None
    prefetchable: bool = False
    discard_group: DiscardGroup | None = None


@dataclass(frozen=True)
class ActivationBlueprint:
    """Precomputed strategy and schedule metadata for one module."""

    strategy: ActivationStrategy
    layer_id: str
    discard_timing: DiscardTiming
    min_bytes: int
    prefetchable: bool
    strategy_spec: StrategySpec
    is_checkpoint_dependency: bool = False

    def activation_kwargs(self) -> dict[str, object]:
        """Return constructor metadata shared by every activation leaf."""
        return {
            "layer_id": self.layer_id,
            "discard_timing": self.discard_timing,
            "min_bytes": self.min_bytes,
            "prefetchable": self.prefetchable,
            "is_checkpoint_dependency": self.is_checkpoint_dependency,
        }


_STRATEGIES: dict[ActivationStrategy, StrategySpec] = {ActivationStrategy.KEEP: StrategySpec()}


def register_strategy(strategy: ActivationStrategy, spec: StrategySpec) -> None:
    """Register one strategy exactly once.

    Raises:
        ValueError: When the strategy is already registered.
    """
    if strategy in _STRATEGIES:
        raise ValueError(f"strategy {strategy.value!r} is already registered")
    _STRATEGIES[strategy] = spec


def get_strategy_spec(strategy: ActivationStrategy) -> StrategySpec:
    """Return the registration record for ``strategy``.

    Raises:
        ValueError: When no leaf registered the strategy.
    """
    spec = _STRATEGIES.get(strategy)
    if spec is None:
        raise ValueError(f"unknown strategy: {strategy!r}")
    return spec
