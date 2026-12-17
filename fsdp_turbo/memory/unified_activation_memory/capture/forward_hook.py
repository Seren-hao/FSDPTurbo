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

from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from contextvars import ContextVar
from functools import wraps

from torch import nn
from torch.utils.hooks import RemovableHandle

from .hook import UnifiedActivationHook


class UnifiedActivationForwardHook(UnifiedActivationHook):
    """Install model-level and module-level forward hooks selected by the plan."""

    def __init__(self) -> None:
        """Create an empty forward hook."""
        super().__init__()
        self._names: dict[nn.Module, str] = {}
        self._module_hooks: dict[nn.Module, list[RemovableHandle]] = {}
        self._model_hooks: dict[nn.Module, list[RemovableHandle]] = {}
        self._in_checkpoint_forward: ContextVar[bool] = ContextVar("uam_checkpoint_forward", default=False)

    def register_model(self, model: nn.Module) -> None:
        """Install execution callbacks; registration errors propagate directly."""
        if model in self._model_hooks or not self.plan.resolver.needs_activation_hooks():
            return
        self._model_hooks[model] = []
        self._model_hooks[model].append(model.register_forward_pre_hook(self.on_model_enter))
        self._model_hooks[model].append(model.register_forward_hook(self.on_model_exit, always_call=True))

    def add_module(self, module: nn.Module, module_path: str) -> None:
        """Install enter/exit hooks on one module selected by the plan."""
        if (
            module in self._module_hooks
            or not self.plan.resolver.needs_activation_hooks()
            or not self.plan.resolver.should_track_module(module_path)
        ):
            return
        self._names[module] = module_path
        self._module_hooks[module] = []
        self._module_hooks[module].append(module.register_forward_pre_hook(self._pre_hook))
        self._module_hooks[module].append(module.register_forward_hook(self._post_hook, always_call=True))

    def close(self) -> None:
        """Remove every model-level and module-level forward hook."""
        with ExitStack() as cleanup:
            for hooks in (self._model_hooks, self._module_hooks):
                for handles in hooks.values():
                    for handle in handles:
                        cleanup.callback(handle.remove)
        self._model_hooks.clear()
        self._module_hooks.clear()
        self._names.clear()

    def on_model_enter(
        self,
        module: nn.Module,
        args: tuple[object, ...],
    ) -> None:
        """Open one execution at the outermost registered model entry."""
        del module, args
        if self._in_checkpoint_forward.get():
            return
        self.plan.start_execution()

    def on_model_exit(
        self,
        module: nn.Module,
        args: tuple[object, ...],
        output: object,
    ) -> None:
        """Close the execution and discard forward-end candidates."""
        del module, args
        if self._in_checkpoint_forward.get():
            return
        self.plan.finish_forward(output)

    def _pre_hook(
        self,
        module: nn.Module,
        args: tuple[object, ...],
    ) -> None:
        del args
        if self._in_checkpoint_forward.get():
            return
        path = self._names.get(module)
        if path is None:
            return
        self.plan.on_module_enter(path, module)

    def _post_hook(
        self,
        module: nn.Module,
        args: tuple[object, ...],
        output: object,
    ) -> None:
        del args
        if self._in_checkpoint_forward.get():
            return
        path = self._names.get(module)
        if path is None:
            return
        self.plan.on_module_exit(path, output)

    def wrap_checkpoint_forward(self, forward: Callable[..., object]) -> Callable[..., object]:
        """Skip UAM module callbacks while this region executes or replays."""
        flag = self._in_checkpoint_forward

        @wraps(forward)
        def wrapped(*args: object, **kwargs: object) -> object:
            token = flag.set(True)
            try:
                return forward(*args, **kwargs)
            finally:
                flag.reset(token)

        return wrapped

    def wrap_skipregion_forward(
        self,
        forward: Callable[..., object],
        module: nn.Module,
        module_path: str,
        capture_tensors: Callable[[str], AbstractContextManager[None]],
    ) -> Callable[..., object]:
        """Run the original skipregion with module callbacks and scoped saved-tensor capture.

        ``capture_tensors`` installs the skipregion's local autograd pack/unpack hooks.
        Parent replay restores boundary outputs without calling this forward.
        """
        flag = self._in_checkpoint_forward

        @wraps(forward)
        def forward_with_capture(*args: object, **kwargs: object) -> object:
            with capture_tensors(module_path):
                token = flag.set(False)
                output = None
                try:
                    self.plan.on_module_enter(module_path, module)
                    try:
                        output = forward(*args, **kwargs)
                        return output
                    finally:
                        self.plan.on_module_exit(module_path, output)
                finally:
                    flag.reset(token)

        return forward_with_capture
