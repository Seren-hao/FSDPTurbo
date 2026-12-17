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

import sys
import weakref
from collections.abc import Collection, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Callable

import torch
from torch.utils.hooks import RemovableHandle

from ..activation.base import (
    ActivationBlueprint,
    StrategyContext,
)
from ..activation.offload.buffer import clear_retired_buffers
from ..activation.offload.host import HostOffloadRuntime
from ..config import UnifiedActivationConfig
from ..utils.classifier import (
    is_model_state,
    is_plain_tensor,
    region_model_state_tensors,
    resolve_base_tensor,
)
from ..utils.enums import TensorRole
from .execution import ExecutionRegistry
from .resolver import ActivationBlueprintResolver, PatternMatcher
from .lifecycle import ActivationLifecycle

if TYPE_CHECKING:
    from ..activation.base import UnifiedActivation
    from ..capture.hook import UnifiedActivationHook


class UnifiedActivationPlan:
    """Coordinate static policy, capture and Host activation lifecycles."""

    def __init__(
        self,
        config: UnifiedActivationConfig,
        *,
        classifier: Callable[[torch.Tensor, torch.nn.Module | None], bool] | None = None,
        matcher: PatternMatcher | None = None,
        hooks: Sequence[UnifiedActivationHook] = (),
    ) -> None:
        """Create shared Host resources and attach the independently owned hooks."""
        self._hooks = tuple(hooks)
        for hook in self._hooks:
            hook.attach(self)
        self._classifier = classifier or is_model_state
        self._model_state_refs: dict[int, Callable[[], torch.Tensor | None]] = {}
        self._model_state_dirty = False
        self._models: list[torch.nn.Module] = []
        self._completion_handles: list[RemovableHandle] = []
        self._module_stack: list[tuple[str, torch.nn.Module]] = []
        self._activations_released = False

        self._strategy_context = StrategyContext(
            host_offload=HostOffloadRuntime.create(
                config.host_pinned_max_bytes,
                config.host_segment_bytes,
                config.host_chunk_bytes,
            ),
            allow_pageable_offload=config.allow_pageable_offload,
        )
        self.resolver = ActivationBlueprintResolver(
            config,
            matcher=matcher,
        )
        self.registry = ExecutionRegistry()
        self.lifecycle = ActivationLifecycle(
            config,
            resolver=self.resolver,
            registry=self.registry,
        )

    def pinned_memory_stats(self) -> dict[str, int]:
        """Return this plan's segment-pool counters, or an empty mapping if absent."""
        return self._strategy_context.host_offload.stats()

    @property
    def activations(self) -> set["UnifiedActivation"]:
        """Return all live activations."""
        return self.lifecycle.activations

    # Model registration / policy

    def register_model(
        self,
        model: torch.nn.Module,
        layer_patterns: Sequence[str] | None = None,
        *,
        collective_modules: Collection[torch.nn.Module] = (),
    ) -> None:
        """Install model callbacks; failures propagate without rolling back prior installs."""
        if any(model is registered for registered in self._models):
            return
        self.resolver.prepare_model(model, layer_patterns, collective_modules=collective_modules)
        if self.resolver.needs_hooks():
            for hook in self._hooks:
                hook.register_model(model)
            for name, module in model.named_modules(remove_duplicate=False):
                if not name:
                    continue
                for hook in self._hooks:
                    hook.add_module(module, name)
            if self.resolver.needs_activation_hooks():
                self._register_completion_hook(model)
        self._models.append(model)
        self._model_state_dirty = True

    def _register_completion_hook(self, model: torch.nn.Module) -> None:
        """Sweep after backward via the input embedding's grad hook."""
        weight = None
        try:
            weight = model.get_input_embeddings().weight
        except (AttributeError, NotImplementedError):
            weight = None
        if weight is None or not weight.requires_grad:
            weight = next(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                None,
            )
        if weight is None:
            return
        handle = torch.autograd.graph.register_multi_grad_hook(
            [weight],
            self._on_backward_complete,
        )
        self._completion_handles.append(handle)

    def _on_backward_complete(self, grads: Sequence[torch.Tensor | None]) -> None:
        """Sweep released activations once backward has finished."""
        del grads
        self.lifecycle.sweep()

    def _register_state_tensors(self, tensors: Sequence[torch.Tensor]) -> None:
        """Record live parameter/buffer tensors by id with weak references."""
        for tensor in tensors:
            try:
                self._model_state_refs[id(tensor)] = weakref.ref(tensor)
            except TypeError:
                # Subclasses without weakref support stay alive as model state.
                self._model_state_refs[id(tensor)] = lambda tensor=tensor: tensor

    def refresh_model_state(self) -> None:
        """Rebuild model-state references from the live registered models."""
        self._model_state_refs = {}
        for model in self._models:
            self._register_state_tensors(region_model_state_tensors(model))
        self._model_state_dirty = False

    def ensure_model_state(self) -> None:
        """Rebuild model-state references once after registration/materialization."""
        if self._model_state_dirty:
            self.refresh_model_state()

    def _is_registered_state(self, tensor: torch.Tensor) -> bool:
        """Return whether ``tensor`` or its base is a registered live tensor."""
        base = resolve_base_tensor(tensor)
        for candidate in (tensor, base):
            reference = self._model_state_refs.get(id(candidate))
            if reference is None:
                continue
            if reference() is candidate:
                return True
            # The address was recycled by another object; rebuild on next use.
            self._model_state_dirty = True
        return False

    def is_model_state(self, tensor: torch.Tensor) -> bool:
        """Return whether ``tensor`` is model state rather than an activation."""
        self.ensure_model_state()
        if self._is_registered_state(tensor):
            return True
        if self._model_state_dirty:
            self.refresh_model_state()
            if self._is_registered_state(tensor):
                return True
        module = self._module_stack[-1][1] if self._module_stack else None
        return self._classifier(tensor, module)

    # Forward / module lifecycle

    def start_execution(self) -> None:
        """Open one automatic root-forward execution."""
        if not torch.is_grad_enabled() or self.registry.current is not None:
            return
        self.ensure_model_state()
        self._strategy_context.host_offload.begin_cycle()
        try:
            self.registry.start()
        except BaseException:
            self._strategy_context.host_offload.seal_cycle()
            raise

    def finish_forward(self, output: object) -> None:
        """Finish the root forward, submit pending offloads and seal Host allocation."""
        state = self.registry.current
        if state is None:
            return
        failed = output is None and sys.exc_info()[0] is not None
        try:
            if failed:
                self.lifecycle.finish_execution(state)
            else:
                self.lifecycle.on_forward_end(state)
                self.registry.retire_if_empty(state)
                if not torch.is_grad_enabled():
                    self.lifecycle.finish_execution(state)
        except BaseException as forward_error:
            try:
                self._finish_forward_sources()
            except Exception as cleanup_error:
                raise forward_error from cleanup_error
            raise
        else:
            self._finish_forward_sources()
        finally:
            self.registry.clear_current()
            self._module_stack.clear()

    def _finish_forward_sources(self) -> None:
        """Release submitted sources and seal the allocation cycle even on failure."""
        try:
            self._strategy_context.host_offload.release_sources()
        finally:
            self._strategy_context.host_offload.seal_cycle()

    def on_module_enter(
        self,
        module_path: str,
        module: torch.nn.Module,
    ) -> None:
        """Record the ordinary capture owner outside native checkpoint interiors."""
        self._module_stack.append((module_path, module))

    def on_module_exit(
        self,
        module_path: str,
        output: object,
    ) -> None:
        """Close the module owner and submit ready Host batches."""
        if not self._module_stack:
            return
        self._module_stack.pop()
        if not torch.is_grad_enabled() or (output is None and sys.exc_info()[0] is not None):
            return
        self.lifecycle.on_module_exit(self.registry.current, module_path)

    def capture_saved_tensor(self, tensor: torch.Tensor) -> tuple[UnifiedActivation, int] | None:
        """Capture an ordinary saved activation using its module's Host policy."""
        if self.registry.current is None:
            return None
        module_path = self._module_stack[-1][0] if self._module_stack else ""
        blueprint = self.resolver.get_policy(module_path).activation_blueprint
        return self._capture(tensor, module_path, blueprint)

    def capture_checkpoint_dependency(
        self,
        tensor: torch.Tensor,
        module_path: str,
        host_blueprint: ActivationBlueprint | None,
    ) -> tuple[UnifiedActivation, int] | None:
        """Capture an eligible checkpoint input in its consumer layer's root queue."""
        if host_blueprint is None or tensor.device.type == "cpu" or tensor.numel() == 0:
            return None
        return self._capture(tensor, module_path, host_blueprint)

    def capture_checkpoint_views(
        self, tensors: Sequence[torch.Tensor], module_path: str, blueprint: ActivationBlueprint
    ) -> UnifiedActivation | None:
        """Keep aliased boundary outputs in one activation so chunking cannot separate their storage."""
        if tensors[0].device.type == "cpu" or not any(tensor.numel() for tensor in tensors):
            return None
        slot = self._capture(tensors[0], module_path, blueprint, tensors[1:])
        return slot[0] if slot is not None else None

    def _capture(
        self,
        tensor: torch.Tensor,
        module_path: str,
        blueprint: ActivationBlueprint,
        extra_tensors: Sequence[torch.Tensor] = (),
    ) -> tuple[UnifiedActivation, int] | None:
        state = self.registry.current
        builder = blueprint.strategy_spec.builder
        if state is None or builder is None or not is_plain_tensor(tensor) or self.is_model_state(tensor):
            return None
        if extra_tensors and any(not is_plain_tensor(value) or self.is_model_state(value) for value in extra_tensors):
            return None
        activation = builder(self._strategy_context, module_path, blueprint)
        try:
            index = activation.append(tensor, TensorRole.SAVED)
            for value in extra_tensors:
                activation.append(value, TensorRole.SAVED)
            activation.seal()
            self.lifecycle.track(activation, state)
        except BaseException as capture_error:
            try:
                self.lifecycle.release(activation)
            except Exception as cleanup_error:
                raise capture_error from cleanup_error
            raise
        return activation, index

    # Recuperate / release / scheduling

    def restore_saved_tensor(self, activation: UnifiedActivation, index: int) -> torch.Tensor:
        """Restore one autograd slot, using demand IO when it was not prefetched."""
        try:
            return activation.recuperate()[index]
        finally:
            self.lifecycle.sweep()

    def close(self) -> None:
        """Remove hooks, release activations, and clear process caches."""
        with ExitStack() as cleanup:
            cleanup.callback(self._module_stack.clear)
            cleanup.callback(self.registry.close)
            cleanup.callback(clear_retired_buffers)
            cleanup.callback(self._strategy_context.host_offload.close)
            cleanup.callback(self._release_activations)
            for hook in self._hooks:
                cleanup.callback(hook.close)
            for handle in self._completion_handles:
                cleanup.callback(handle.remove)
        self._completion_handles.clear()

    def _release_activations(self) -> None:
        self.lifecycle.close()
        self._activations_released = True

    @property
    def activations_released(self) -> bool:
        """Whether teardown has released activations and their backend clients."""
        return self._activations_released
