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

from dataclasses import dataclass, field
from typing import Final, TYPE_CHECKING

from .enums import ActivationState, ActivationStrategy, DiscardTiming

if TYPE_CHECKING:
    from ..activation.base import UnifiedActivation

RELEASABLE_STATES: Final[frozenset[ActivationState]] = frozenset(
    {
        ActivationState.RESIDENT,
        ActivationState.DISCARDED,
        ActivationState.PREFETCHING,
        ActivationState.FAILED,
    }
)


@dataclass
class HostBatchQueue:
    """Index one payload class and its pending per-layer Host batches."""

    entries_by_layer: dict[str, list["UnifiedActivation"]] = field(default_factory=dict)
    _layer_candidates: dict[str, list["UnifiedActivation"]] = field(default_factory=dict)
    _forward_candidates: list["UnifiedActivation"] = field(default_factory=list)

    def track(self, activation: "UnifiedActivation") -> None:
        """Index one activation and classify its eligible submission boundary."""
        self.entries_by_layer.setdefault(activation.layer_id, []).append(activation)
        if activation.strategy is ActivationStrategy.KEEP or activation.discard_timing is DiscardTiming.NEVER:
            return
        self._forward_candidates.append(activation)
        if activation.discard_timing is DiscardTiming.LAYER_END:
            self._layer_candidates.setdefault(activation.layer_id, []).append(activation)

    def pending(self, layer_id: str | None = None) -> tuple["UnifiedActivation", ...]:
        """Return pending candidates at a layer or forward submission boundary."""
        return tuple(self._forward_candidates if layer_id is None else self._layer_candidates.get(layer_id, ()))

    def ready_chunk(self, layer_id: str, chunk_bytes: int | None) -> tuple["UnifiedActivation", ...]:
        """Select this layer's pending chunk when its logical byte threshold is met."""
        if chunk_bytes is None:
            return ()
        candidates = self.pending(layer_id)
        return candidates if sum(item.payload_nbytes for item in candidates) >= chunk_bytes else ()

    def drop_pending(self, activation: "UnifiedActivation") -> None:
        """Remove a handled candidate without dropping its live restore index."""
        layer = self._layer_candidates.get(activation.layer_id)
        if layer is not None and activation in layer:
            layer.remove(activation)
            if not layer:
                self._layer_candidates.pop(activation.layer_id)
        if activation in self._forward_candidates:
            self._forward_candidates.remove(activation)

    def remove(self, activation: "UnifiedActivation") -> None:
        """Forget a released activation in both pending and restore indexes."""
        self.drop_pending(activation)
        entries = self.entries_by_layer.get(activation.layer_id)
        if entries is not None and activation in entries:
            entries.remove(activation)
            if not entries:
                self.entries_by_layer.pop(activation.layer_id)


@dataclass(eq=False)
class ExecutionState:
    """Own one forward's layer progress and independent Host payload queues."""

    activation_batches: HostBatchQueue = field(default_factory=HostBatchQueue)
    checkpoint_batches: HostBatchQueue | None = None
    layer_order: list[str] = field(default_factory=list)
    layer_indices: dict[str, int] = field(default_factory=dict)
    prefetch_scheduled_layers: set[str] = field(default_factory=set)
    activations: set["UnifiedActivation"] = field(default_factory=set)
    forward_done: bool = False

    def batch_queue_for(self, activation: UnifiedActivation) -> HostBatchQueue:
        """Select the ordinary queue or lazily create the checkpoint dependency queue."""
        if not activation.is_checkpoint_dependency:
            return self.activation_batches
        if self.checkpoint_batches is None:
            self.checkpoint_batches = HostBatchQueue()
        return self.checkpoint_batches

    @property
    def host_batch_queues(self) -> tuple[HostBatchQueue, ...]:
        """Visit ordinary batches before root and boundary dependency batches."""
        if self.checkpoint_batches is None:
            return (self.activation_batches,)
        return self.activation_batches, self.checkpoint_batches


_ALLOWED_TRANSITIONS: Final[dict[ActivationState, frozenset[ActivationState]]] = {
    ActivationState.CAPTURING: frozenset({ActivationState.RESIDENT, ActivationState.RELEASED}),
    ActivationState.RESIDENT: frozenset({ActivationState.DISCARDING, ActivationState.RELEASED}),
    ActivationState.DISCARDING: frozenset(
        {
            ActivationState.DISCARDED,
            ActivationState.RESIDENT,
            ActivationState.FAILED,
            ActivationState.RELEASED,
        }
    ),
    ActivationState.DISCARDED: frozenset(
        {
            ActivationState.PREFETCHING,
            ActivationState.RECUPERATING,
            ActivationState.RELEASED,
        }
    ),
    ActivationState.PREFETCHING: frozenset(
        {
            ActivationState.RECUPERATING,
            ActivationState.DISCARDED,
            ActivationState.RELEASED,
        }
    ),
    ActivationState.RECUPERATING: frozenset(
        {
            ActivationState.RESIDENT,
            ActivationState.FAILED,
            ActivationState.RELEASED,
        }
    ),
    ActivationState.FAILED: frozenset({ActivationState.RELEASED}),
    ActivationState.RELEASED: frozenset(),
}


class ActivationStateError(RuntimeError):
    """Raised when a lifecycle method is called in an invalid state."""

    def __init__(
        self,
        label: str,
        current: ActivationState,
        action: str,
    ) -> None:
        """Describe an invalid lifecycle action."""
        super().__init__(f"activation {label!r} cannot perform {action!r} in state {current.value!r}")


class ActivationUnavailable(RuntimeError):
    """Raised when a strategy declines; the caller keeps the activation resident."""

    def __init__(self, reason: str = "unavailable") -> None:
        """Record why the strategy declined."""
        super().__init__(reason)


def validate_transition(
    current: ActivationState,
    new: ActivationState,
    label: str = "<activation>",
) -> None:
    """Validate one state transition.

    Raises:
        ActivationStateError: When the transition is not allowed.
    """
    if current is new:
        return
    if new not in _ALLOWED_TRANSITIONS[current]:
        raise ActivationStateError(
            label,
            current,
            f"transition to {new.value!r}",
        )
