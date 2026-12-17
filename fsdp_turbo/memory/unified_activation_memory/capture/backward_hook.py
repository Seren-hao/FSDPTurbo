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

from contextlib import ExitStack

from torch import nn
from torch.utils.hooks import RemovableHandle

from .hook import UnifiedActivationHook


class UnifiedActivationBackwardHook(UnifiedActivationHook):
    """Prefetch offloaded activations before a layer's backward runs."""

    def __init__(self) -> None:
        """Create an empty backward hook."""
        super().__init__()
        self._names: dict[nn.Module, str] = {}
        self._module_hooks: dict[nn.Module, RemovableHandle] = {}

    def add_module(self, module: nn.Module, module_path: str) -> None:
        """Install a backward pre-hook on each module selected by the plan."""
        if module in self._module_hooks or not self.plan.resolver.should_prefetch_module(module_path):
            return
        self._module_hooks[module] = module.register_full_backward_pre_hook(self._pre_hook)
        self._names[module] = module_path

    def close(self) -> None:
        """Remove all backward hooks."""
        with ExitStack() as cleanup:
            for handle in self._module_hooks.values():
                cleanup.callback(handle.remove)
        self._module_hooks.clear()
        self._names.clear()

    def _pre_hook(
        self,
        module: nn.Module,
        grad_output: tuple[object, ...],
    ) -> None:
        del grad_output
        path = self._names.get(module)
        if path is not None:
            self.plan.lifecycle.prefetch_for_backward(path)
