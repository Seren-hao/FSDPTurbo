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

from collections.abc import Callable, Collection
from pathlib import Path
from typing import Sequence

import torch

from .capture.checkpoint_hook import RecomputeContextFactory, UnifiedActivationCheckpointHook
from .activation.offload.host import HostOffloadRuntime
from .capture.backward_hook import UnifiedActivationBackwardHook
from .capture.forward_hook import UnifiedActivationForwardHook
from .capture.saved_tensor_hook import UnifiedActivationSavedTensorHook
from .config import UnifiedActivationConfig
from .plan import PatternMatcher, UnifiedActivationPlan


class UnifiedActivationManager:
    """User-facing UAM runtime: construction and model registration."""

    def __init__(
        self,
        config: UnifiedActivationConfig,
        *,
        model: torch.nn.Module | Sequence[torch.nn.Module] | None = None,
        layer_patterns: Sequence[str] | None = None,
        classifier: Callable[[torch.Tensor, torch.nn.Module | None], bool] | None = None,
        recompute_context: RecomputeContextFactory | None = None,
        matcher: PatternMatcher | None = None,
    ) -> None:
        """Initialize hooks first, then hand them to the plan.

        ``recompute_context`` is the checkpoint extension seam: it is called once
        per checkpoint at the original forward with the checkpointed module and
        must return a re-entrant context that is entered again on every replay.
        The training framework forwards its registered model replay contexts
        here, so UAM itself imports no framework code.

        Args:
            config: Policy and Host-pool construction options.
            model: Optional model or models to register immediately.
            layer_patterns: Optional override for the resolver's layer roots.
            classifier: Optional model-state predicate.
            recompute_context: Replay-context factory, or ``None``.
            matcher: Optional module-name matcher.
        """
        self.config = config
        forward_hook = UnifiedActivationForwardHook()
        saved_tensor_hook = UnifiedActivationSavedTensorHook()
        self.hooks = [
            forward_hook,
            saved_tensor_hook,
            UnifiedActivationBackwardHook(),
            UnifiedActivationCheckpointHook(
                forward_hook=forward_hook,
                saved_tensor_hook=saved_tensor_hook,
                recompute_context=recompute_context,
            ),
        ]
        self.plan = UnifiedActivationPlan(
            config,
            classifier=classifier,
            matcher=matcher,
            hooks=self.hooks,
        )
        self._closed = False
        self._closing = False
        if model is not None:
            self.register_model(model, layer_patterns)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        model: torch.nn.Module | Sequence[torch.nn.Module] | None = None,
        layer_patterns: Sequence[str] | None = None,
        classifier: Callable[[torch.Tensor, torch.nn.Module | None], bool] | None = None,
        recompute_context: RecomputeContextFactory | None = None,
        matcher: PatternMatcher | None = None,
    ) -> "UnifiedActivationManager":
        """Build a manager from a standalone policy or a training YAML.

        Keyword arguments are forwarded to :class:`UnifiedActivationManager`.
        """
        return cls(
            UnifiedActivationConfig.load_from_yaml(path),
            model=model,
            layer_patterns=layer_patterns,
            classifier=classifier,
            recompute_context=recompute_context,
            matcher=matcher,
        )

    def register_model(
        self,
        model: torch.nn.Module | Sequence[torch.nn.Module],
        layer_patterns: Sequence[str] | None = None,
        *,
        collective_modules: Collection[torch.nn.Module] = (),
    ) -> None:
        """Declare collective modules on first registration to prevent unsafe output replay."""
        if self._closing:
            raise RuntimeError("cannot register a model after close() has started")
        models = [model] if isinstance(model, torch.nn.Module) else list(model)
        for chunk in models:
            if not isinstance(chunk, torch.nn.Module):
                raise TypeError("model must be a torch.nn.Module or a sequence of them")
            self.plan.register_model(chunk, layer_patterns, collective_modules=collective_modules)

    def close(self) -> None:
        """Remove hooks and clear process-level caches."""
        if self._closed:
            return
        self._closing = True
        try:
            self.plan.close()
        except BaseException as plan_error:
            if self.plan.activations_released:
                try:
                    HostOffloadRuntime.shutdown()
                except BaseException as cleanup_error:
                    raise plan_error from cleanup_error
            raise
        HostOffloadRuntime.shutdown()
        self._closed = True
