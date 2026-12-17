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

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils.constants import DEFAULT_HOST_CHUNK_BYTES, DEFAULT_HOST_PINNED_MAX_BYTES, DEFAULT_HOST_SEGMENT_BYTES
from .utils.enums import ActivationStrategy, DiscardTiming
from .utils.parser import (
    PolicyDocument,
    PolicyPlan,
    load_policy_document,
    parse_policy_document,
)


@dataclass(frozen=True)
class ActivationRule:
    """One module-path policy scope.

    Attributes:
        module_pattern: Unique module scope pattern. The pattern is matched
            segment-by-segment and applies to the whole subtree; the nearest
            matching ancestor wins.
        strategy: Management strategy for matching activations.
        discard_timing: When the activation may be discarded.
        min_bytes: Host storage-window size floor; it does not select checkpoint regions.
        early_stop: Allow early stopping outside regions that replay declared collectives.
        offload_inputs: Try Host offload for checkpoint inputs using the shared budget.
        with_output: Rebuild outputs only when replay stays within one FSDP unit and runs no collectives.
    """

    module_pattern: str
    strategy: ActivationStrategy
    discard_timing: DiscardTiming = DiscardTiming.LAYER_END
    min_bytes: int = 0
    early_stop: bool = False
    offload_inputs: bool = False
    with_output: bool = False

    def __post_init__(self) -> None:
        """Validate one rule independently of the enclosing config."""
        if not isinstance(self.module_pattern, str) or not self.module_pattern.strip():
            raise ValueError("rule module_pattern must be a non-empty string")
        if not isinstance(self.strategy, ActivationStrategy):
            raise TypeError("rule strategy must be an ActivationStrategy")
        if not isinstance(self.discard_timing, DiscardTiming):
            raise TypeError("rule discard_timing must be a DiscardTiming")
        if isinstance(self.min_bytes, bool) or not isinstance(self.min_bytes, int):
            raise TypeError("rule min_bytes must be an integer")
        if self.min_bytes < 0:
            raise ValueError("rule min_bytes must be non-negative")
        for name in ("early_stop", "offload_inputs", "with_output"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(f"rule {name} must be a boolean")
            if value and self.strategy is not ActivationStrategy.RECOMPUTE:
                raise ValueError(f"rule {name} is only supported for recompute")


@dataclass(frozen=True)
class UnifiedActivationConfig:
    """Construction options for a UAM runtime.

    Attributes:
        default_strategy: Strategy used when no scope matches.
        rules: Module scopes; the nearest matching ancestor wins.
        discard_timing: Default discard timing.
        prefetch_distance: Number of layers to prefetch ahead during backward.
        keep_last_layer: Number of trailing layer roots of each registered
            model kept resident. ``0`` disables it. Explicit recompute
            rules still apply; every other activation in those layers uses
            ``KEEP`` instead of offload.
        layer_patterns: Optional programmatic override for the layer roots.
            Policy documents do not set it; when empty, the resolver derives
            layer roots from the policy scopes, then from the model structure.
        allow_pageable_offload: Allow host offload to fall back to pageable
            memory when no pinned buffer can be allocated (default ``False``).
        host_chunk_bytes: Dispatch host offload once this many bytes of the
            current layer are pending. ``0`` groups each activation alone,
            ``None`` waits for the layer/forward submission boundary.
            In policy documents, ``16`` and ``"16 MB"`` both mean 16,777,216 bytes.
        host_pinned_max_bytes: Optional manager-local budget; defaults to 64 GB.
        host_segment_bytes: Ordinary segment backing size; defaults to 4 GB.
    """

    default_strategy: ActivationStrategy = ActivationStrategy.KEEP
    rules: tuple[ActivationRule, ...] = field(default_factory=tuple)
    discard_timing: DiscardTiming = DiscardTiming.LAYER_END
    prefetch_distance: int = 1
    keep_last_layer: int = 1
    layer_patterns: tuple[str, ...] = field(default_factory=tuple)
    allow_pageable_offload: bool = False
    host_chunk_bytes: int | None = DEFAULT_HOST_CHUNK_BYTES
    host_pinned_max_bytes: int | None = DEFAULT_HOST_PINNED_MAX_BYTES
    host_segment_bytes: int = DEFAULT_HOST_SEGMENT_BYTES

    def __post_init__(self) -> None:
        """Validate rule patterns and numeric options."""
        if not isinstance(self.default_strategy, ActivationStrategy):
            raise TypeError("default_strategy must be an ActivationStrategy")
        if self.default_strategy is ActivationStrategy.RECOMPUTE:
            raise ValueError("default_strategy must not be recompute: a recompute region needs a module boundary")
        if not isinstance(self.discard_timing, DiscardTiming):
            raise TypeError("discard_timing must be a DiscardTiming")
        if isinstance(self.prefetch_distance, bool) or not isinstance(self.prefetch_distance, int):
            raise TypeError("prefetch_distance must be an integer")
        if self.prefetch_distance < 0:
            raise ValueError("prefetch_distance must be non-negative")
        if isinstance(self.keep_last_layer, bool):
            # Legacy policies used true/false; keep them working as 1/0.
            object.__setattr__(self, "keep_last_layer", int(self.keep_last_layer))
        elif not isinstance(self.keep_last_layer, int):
            raise TypeError("keep_last_layer must be a non-negative integer")
        if self.keep_last_layer < 0:
            raise ValueError("keep_last_layer must be non-negative")
        if not isinstance(self.allow_pageable_offload, bool):
            raise TypeError("allow_pageable_offload must be a boolean")
        if self.host_chunk_bytes is not None:
            if isinstance(self.host_chunk_bytes, bool) or not isinstance(self.host_chunk_bytes, int):
                raise TypeError("host_chunk_bytes must be an integer or None")
            if self.host_chunk_bytes < 0:
                raise ValueError("host_chunk_bytes must be non-negative")
        for name, value in (
            ("host_segment_bytes", self.host_segment_bytes),
            ("host_pinned_max_bytes", self.host_pinned_max_bytes),
        ):
            if name == "host_pinned_max_bytes" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"pinned_pool {name} must be a positive integer in bytes")
        if self.host_pinned_max_bytes is not None and self.host_segment_bytes > self.host_pinned_max_bytes:
            raise ValueError("pinned_pool host_segment_bytes must not exceed host_pinned_max_bytes")
        for pattern in self.layer_patterns:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError("layer_patterns must contain non-empty strings")

        patterns: set[str] = set()
        for rule in self.rules:
            if not isinstance(rule, ActivationRule):
                raise TypeError("rules must contain ActivationRule objects")
            if rule.module_pattern in patterns:
                raise ValueError(f"duplicate rule module_pattern: {rule.module_pattern!r}")
            patterns.add(rule.module_pattern)
        default_uses_host = (
            self.default_strategy is ActivationStrategy.OFFLOAD_HOST and self.discard_timing is not DiscardTiming.NEVER
        )
        rules_use_host = any(
            (rule.strategy is ActivationStrategy.OFFLOAD_HOST or rule.offload_inputs)
            and rule.discard_timing is not DiscardTiming.NEVER
            for rule in self.rules
        )
        if self.host_pinned_max_bytes is None and (default_uses_host or rules_use_host):
            raise ValueError(
                "config.host.pinned_pool.max_bytes is required for Host offload, including checkpoint inputs"
            )

    @classmethod
    def load_from_yaml(cls, path: str | Path) -> UnifiedActivationConfig:
        """Load a UAM policy YAML file into a typed runtime config."""
        return cls._from_policy_document(load_policy_document(path))

    @classmethod
    def from_policy_mapping(
        cls,
        document: Mapping[str, Any],
    ) -> UnifiedActivationConfig:
        """Build a runtime config from an in-memory policy document."""
        return cls._from_policy_document(parse_policy_document(document))

    @classmethod
    def _from_policy_document(
        cls,
        document: PolicyDocument,
    ) -> UnifiedActivationConfig:
        """Adapt a parsed policy document into a typed runtime config."""
        runtime = document.runtime
        default_strategy = _strategy_from_policy_plan(document.default_plan)
        timing = DiscardTiming(runtime.discard_timing)
        rules = tuple(
            ActivationRule(
                module_pattern=rule.module,
                strategy=_strategy_from_policy_plan(rule.plan),
                discard_timing=timing,
                min_bytes=rule.min_bytes,
                early_stop=rule.plan.early_stop,
                offload_inputs=rule.plan.offload_inputs,
                with_output=rule.plan.with_output,
            )
            for rule in document.rules
        )
        return cls(
            default_strategy=default_strategy,
            rules=rules,
            discard_timing=timing,
            prefetch_distance=runtime.prefetch_distance,
            keep_last_layer=runtime.keep_last_layer,
            allow_pageable_offload=runtime.allow_pageable_offload,
            host_chunk_bytes=runtime.host_chunk_bytes,
            host_pinned_max_bytes=runtime.host_pinned_max_bytes,
            host_segment_bytes=runtime.host_segment_bytes,
        )


_BACKEND_STRATEGIES: dict[str, ActivationStrategy] = {
    "cpu": ActivationStrategy.OFFLOAD_HOST,
    "host": ActivationStrategy.OFFLOAD_HOST,
}


def _strategy_from_policy_plan(plan: PolicyPlan) -> ActivationStrategy:
    if plan.strategy == "keep":
        return ActivationStrategy.KEEP
    if plan.strategy == "recompute":
        return ActivationStrategy.RECOMPUTE
    # The parser only emits "offload" with a validated non-local backend.
    return _BACKEND_STRATEGIES[plan.backend or ""]
