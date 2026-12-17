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

from ..utils.state import ExecutionState


class ExecutionRegistry:
    """Own the set of live forwards and the currently active one."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._executions: list[ExecutionState] = []
        self._current: ExecutionState | None = None

    @property
    def executions(self) -> list[ExecutionState]:
        """Return the live execution states (mutable internal list)."""
        return self._executions

    @property
    def current(self) -> ExecutionState | None:
        """Return the currently active forward state, if any."""
        return self._current

    def start(self) -> ExecutionState:
        """Create and activate one forward state."""
        state = ExecutionState()
        self._executions.append(state)
        self._current = state
        return state

    def clear_current(self) -> None:
        """Clear the active forward marker."""
        self._current = None

    def remove(self, state: ExecutionState) -> None:
        """Remove one state from the live set if present."""
        if state in self._executions:
            self._executions.remove(state)

    def retire_if_empty(self, state: ExecutionState) -> None:
        """Remove a completed/non-current state once it has no activations."""
        if state.activations or state not in self._executions:
            return
        if state.forward_done or state is not self._current:
            self._executions.remove(state)

    def close(self) -> None:
        """Clear all state after activations have been released."""
        self._executions.clear()
        self._current = None
