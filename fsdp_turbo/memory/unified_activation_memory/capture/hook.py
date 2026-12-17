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

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..plan import UnifiedActivationPlan


class UnifiedActivationHook:
    """Base class for one independent hook installation."""

    def __init__(self) -> None:
        """Create an unbound hook."""
        self._plan: UnifiedActivationPlan | None = None

    def attach(self, plan: UnifiedActivationPlan) -> None:
        """Bind this hook to the plan that owns all decisions."""
        self._plan = plan

    @property
    def plan(self) -> UnifiedActivationPlan:
        """Return the bound plan."""
        if self._plan is None:
            raise RuntimeError("hook is not attached to a plan")
        return self._plan

    def register_model(self, model: torch.nn.Module) -> None:
        """Install model-level callbacks when needed."""

    def add_module(self, module: torch.nn.Module, module_path: str) -> None:
        """Install per-module callbacks when the plan selects this module."""

    def close(self) -> None:
        """Remove installed callbacks and release hook resources."""
