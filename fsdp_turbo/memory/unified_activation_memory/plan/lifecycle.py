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

from collections.abc import Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING

from ..activation.base import get_strategy_spec
from ..config import UnifiedActivationConfig
from ..utils.enums import ActivationStrategy
from ..utils.state import ExecutionState

if TYPE_CHECKING:
    from ..activation.base import UnifiedActivation
    from .execution import ExecutionRegistry
    from .resolver import ActivationBlueprintResolver


class ActivationLifecycle:
    """Own activation tracking, discard scheduling, and release."""

    def __init__(
        self,
        config: UnifiedActivationConfig,
        *,
        resolver: "ActivationBlueprintResolver",
        registry: "ExecutionRegistry",
    ) -> None:
        """Bind activation lifecycle to policy and execution state."""
        self._config = config
        self._resolver = resolver
        self._registry = registry
        self.activations: set["UnifiedActivation"] = set()
        self._release_candidates: set["UnifiedActivation"] = set()

    # Registration and candidate classification

    def track(
        self,
        activation: "UnifiedActivation",
        state: ExecutionState,
    ) -> None:
        """Register one sealed activation and classify its discard candidates."""
        self.activations.add(activation)
        state.activations.add(activation)
        state.batch_queue_for(activation).track(activation)
        self._release_candidates.add(activation)

    # Forward candidate scheduling

    def on_module_exit(
        self,
        state: ExecutionState | None,
        module_path: str,
    ) -> None:
        """Submit ready chunks within a layer and flush its tail when the layer exits."""
        if state is None or state.forward_done:
            return
        layer_id = self._resolver.layer_id_for_module(module_path)
        is_layer_exit = self._resolver.is_layer_root(module_path)
        if is_layer_exit and layer_id not in state.layer_indices:
            state.layer_indices[layer_id] = len(state.layer_order)
            state.layer_order.append(layer_id)
        for queue in state.host_batch_queues:
            if is_layer_exit:
                candidates = queue.pending(layer_id)
            else:
                candidates = queue.ready_chunk(layer_id, self._config.host_chunk_bytes)
            self.discard(candidates)

    def on_forward_end(
        self,
        state: ExecutionState | None,
    ) -> None:
        """Submit both queues' remaining candidates regardless of chunk size."""
        if state is None or state.forward_done:
            return
        state.forward_done = True
        for queue in state.host_batch_queues:
            self.discard(queue.pending())

    def prefetch_for_backward(
        self,
        module_path: str,
    ) -> None:
        """Prefetch target layers before a backward layer runs."""
        layer_id = module_path
        if not self._resolver.is_layer_root(layer_id):
            layer_id = self._resolver.get_policy(module_path).activation_blueprint.layer_id
        for state in reversed(self._registry.executions):
            index = state.layer_indices.get(layer_id)
            if index is None:
                continue
            for offset in range(1, self._config.prefetch_distance + 1):
                target = index - offset
                if target < 0:
                    break
                target_layer = state.layer_order[target]
                if target_layer in state.prefetch_scheduled_layers:
                    continue
                state.prefetch_scheduled_layers.add(target_layer)
                for queue in state.host_batch_queues:
                    for activation in queue.entries_by_layer.get(target_layer, ()):
                        if activation.prefetchable:
                            activation.prefetch()
            return

    def discard(
        self,
        activations: Sequence["UnifiedActivation"],
    ) -> None:
        """Discard grouped candidates and remove them from the pending indexes."""
        if not activations:
            return
        groups: dict[tuple[ActivationStrategy, str, bool], list["UnifiedActivation"]] = {}
        for activation in activations:
            groups.setdefault(
                (activation.strategy, activation.layer_id, activation.is_checkpoint_dependency),
                [],
            ).append(activation)
        for (strategy, layer_id, _is_checkpoint_dependency), group in groups.items():
            batch = get_strategy_spec(strategy).discard_group
            if batch is None:
                for activation in group:
                    activation.discard()
            else:
                batch(group, layer_id)
            state = self._registry.current
            if state is not None:
                for activation in group:
                    state.batch_queue_for(activation).drop_pending(activation)
        self.sweep()

    # Refcount, release, and execution teardown

    def note_ref_dropped(self, activation: "UnifiedActivation") -> None:
        """Release or defer after the final autograd reference disappears."""
        result = activation.try_release()
        if result == "released":
            self._forget(activation)
        elif result == "pending":
            self._release_candidates.add(activation)

    def release(self, activation: "UnifiedActivation") -> None:
        """Release one activation and remove it from every index."""
        activation.release()
        self._forget(activation)

    def _forget(self, activation: "UnifiedActivation") -> None:
        self._release_candidates.discard(activation)
        self.activations.discard(activation)
        state: ExecutionState | None = None
        for candidate in tuple(self._registry.executions):
            if activation not in candidate.activations:
                continue
            state = candidate
            state.activations.discard(activation)
            state.batch_queue_for(activation).remove(activation)
            self._registry.retire_if_empty(state)
            break

    def finish_execution(self, state: ExecutionState) -> None:
        """Release every activation belonging to one forward state."""
        for activation in tuple(state.activations):
            self.release(activation)
        self._registry.remove(state)

    def sweep(self) -> None:
        """Release zero-reference activations in a releasable state."""
        for activation in tuple(self._release_candidates):
            result = activation.try_release()
            if result == "referenced":
                self._release_candidates.discard(activation)
            elif result == "released":
                self._forget(activation)

    def close(self) -> None:
        """Release every live execution."""
        with ExitStack() as cleanup:
            for activation in tuple(self.activations):
                cleanup.callback(self.release, activation)
