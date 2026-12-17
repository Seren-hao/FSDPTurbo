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

"""Invocation-owned boundary reuse for saved regions inside a native checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

if TYPE_CHECKING:
    from .saved_tensor_hook import SavedTensorValue


class _SavedSkipRegionOutput:
    """Keep boundary values and RNG state without retaining the original output graph."""

    def __init__(
        self,
        module_path: str,
        output: object,
        inputs: tuple[object, ...],
        save_boundary_outputs: Callable[[list[torch.Tensor]], list[SavedTensorValue]],
    ) -> None:
        self.module_path = module_path
        self._output_leaves, self._output_spec = tree_flatten(output)
        output_tensors: list[torch.Tensor] = []
        self._leaf_to_tensor: dict[int, int] = {}
        tensor_indices: dict[int, int] = {}
        for index, leaf in enumerate(self._output_leaves):
            if isinstance(leaf, torch.Tensor):
                identity = id(leaf)
                if identity not in tensor_indices:
                    tensor_indices[identity] = len(output_tensors)
                    output_tensors.append(leaf)
                self._leaf_to_tensor[index] = tensor_indices[identity]
                self._output_leaves[index] = None
        self._saved_tensors = save_boundary_outputs(output_tensors)
        self._cpu_rng_state = torch.random.get_rng_state()
        input_leaves = tree_flatten(inputs)[0]
        devices = {leaf.device for leaf in input_leaves if isinstance(leaf, torch.Tensor) and leaf.device.type != "cpu"}
        get_rng_state = getattr(torch.accelerator, "get_rng_state", None)
        set_rng_state = getattr(torch.accelerator, "set_rng_state", None)
        if devices and (get_rng_state is None or set_rng_state is None):
            raise RuntimeError(
                "device RNG capture requires set_accelerator_compatible(); "
                "call it before enabling UAM outside FSDPTurbo."
            )
        self._device_rng_states = {device: get_rng_state(device) for device in devices}

    def restore(self) -> object:
        restored_tensors = [
            value.unpack().detach().requires_grad_(value.requires_grad) for value in self._saved_tensors
        ]
        output_leaves = list(self._output_leaves)
        for leaf_index, tensor_index in self._leaf_to_tensor.items():
            output_leaves[leaf_index] = restored_tensors[tensor_index]
        torch.random.set_rng_state(self._cpu_rng_state)
        for device, state in self._device_rng_states.items():
            torch.accelerator.set_rng_state(state, device)
        return tree_unflatten(output_leaves, self._output_spec)

    def check_versions(self) -> None:
        for value in self._saved_tensors:
            value.check_version()


class CheckpointInvocation:
    """Own one checkpoint call's saved skipregions, replay cursor and context boundary."""

    def __init__(
        self,
        current_invocation: ContextVar[CheckpointInvocation | None],
        checkpoint_contexts: Callable[[], tuple[AbstractContextManager[None], AbstractContextManager[None]]],
    ) -> None:
        """Keep records in the native graph, independent of other calls to the same module."""
        self._current_invocation = current_invocation
        self._checkpoint_contexts = checkpoint_contexts
        self._saved_outputs: list[_SavedSkipRegionOutput] = []
        self._replay_index = 0
        self._is_replaying = False
        self._is_closed = False

    def contexts(self) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
        """Attach invocation identity to the native original and replay contexts."""
        forward_context, replay_context = self._checkpoint_contexts()
        return (
            _CheckpointPhaseContext(self, forward_context, is_replaying=False),
            _CheckpointPhaseContext(self, replay_context, is_replaying=True),
        )

    def run_or_restore_skipregion(
        self,
        module_path: str,
        forward_with_capture: Callable[..., object],
        args: tuple[object, ...],
        kwargs: dict[str, object],
        save_boundary_outputs: Callable[[list[torch.Tensor]], list[SavedTensorValue]],
    ) -> object:
        """Execute once or restore the next boundary while native checkpoint owns the parent."""
        if self._is_replaying:
            if (
                self._replay_index >= len(self._saved_outputs)
                or self._saved_outputs[self._replay_index].module_path != module_path
            ):
                raise RuntimeError(f"checkpoint skipregion call sequence changed at {module_path!r}")
            saved_output = self._saved_outputs[self._replay_index]
            self._replay_index += 1
            return saved_output.restore()
        self.check_saved_output_versions()
        input_leaves = tree_flatten((args, kwargs))[0]
        input_versions = [(leaf, leaf._version) for leaf in input_leaves if isinstance(leaf, torch.Tensor)]
        output = forward_with_capture(*args, **kwargs)
        if any(tensor._version != version for tensor, version in input_versions):
            raise RuntimeError(f"saved skipregion {module_path!r} modified its input in-place")
        self._saved_outputs.append(_SavedSkipRegionOutput(module_path, output, (args, kwargs), save_boundary_outputs))
        return output

    def check_saved_output_versions(self) -> None:
        """Validate live source versions before a later skipregion can submit their Host copies."""
        for output in self._saved_outputs:
            output.check_versions()

    def validate_completed_phase(self) -> None:
        """Validate an uninterrupted phase and release boundaries if validation fails."""
        try:
            if self._is_replaying:
                if self._replay_index != len(self._saved_outputs):
                    raise RuntimeError("checkpoint skipregion call sequence changed during replay")
            else:
                self.check_saved_output_versions()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release boundary leases after replay, failure, graph disposal or manager close."""
        self._saved_outputs.clear()
        self._is_closed = True


class _CheckpointPhaseContext(AbstractContextManager[None]):
    """Bind invocation identity and user context for one native checkpoint phase."""

    def __init__(
        self, invocation: CheckpointInvocation, user_context: AbstractContextManager[None], *, is_replaying: bool
    ) -> None:
        self._invocation = invocation
        self._user_context = user_context
        self._is_replaying = is_replaying

    def __enter__(self) -> None:
        invocation = self._invocation
        if invocation._is_closed:
            raise RuntimeError("saved checkpoint skipregions support one backward per graph")
        invocation._replay_index = 0
        invocation._is_replaying = self._is_replaying
        self._context_stack = ExitStack()
        token = invocation._current_invocation.set(invocation)
        self._context_stack.callback(invocation._current_invocation.reset, token)
        try:
            self._context_stack.enter_context(self._user_context)
        except BaseException:
            try:
                self._context_stack.close()
            finally:
                invocation._is_replaying = False
                invocation.close()
            raise

    def __exit__(self, *exc_info: object) -> bool:
        try:
            if exc_info[0] is None:
                self._invocation.validate_completed_phase()
            return self._context_stack.__exit__(*exc_info)
        finally:
            self._context_stack.close()
            self._invocation._is_replaying = False
            if self._is_replaying or exc_info[0] is not None:
                self._invocation.close()
