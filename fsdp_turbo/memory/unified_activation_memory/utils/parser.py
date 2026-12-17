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

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .constants import (
    DEFAULT_HOST_CHUNK_BYTES,
    DEFAULT_HOST_CHUNK_MB,
    DEFAULT_HOST_PINNED_MAX_BYTES,
    DEFAULT_HOST_SEGMENT_BYTES,
)

_STRATEGY_SECTIONS = ("keep", "offload", "recompute")
_OFFLOAD_BACKENDS = {"cpu", "host"}
_BYTES_PER_UNIT = {"Bytes": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}
_SECTION_CONFIG_KEYS: dict[str, set[str]] = {
    "keep": set(),
    "offload": {"backend", "min_bytes"},
    "recompute": {"with_output", "early_stop", "offload_inputs", "min_bytes"},
}


@dataclass(frozen=True)
class PolicyPlan:
    """One parsed strategy/backend pair from a policy document."""

    strategy: str
    backend: str | None = None
    early_stop: bool = False
    offload_inputs: bool = False
    with_output: bool = False


@dataclass(frozen=True)
class PolicyRule:
    """One parsed module scope from a policy document."""

    module: str
    plan: PolicyPlan
    min_bytes: int = 0


@dataclass(frozen=True)
class PolicyRuntime:
    """Runtime options parsed from the ``config`` section."""

    prefetch_distance: int = 1
    keep_last_layer: int = 1
    discard_timing: str = "layer_end"
    allow_pageable_offload: bool = False
    host_chunk_bytes: int | None = DEFAULT_HOST_CHUNK_BYTES
    host_pinned_max_bytes: int | None = DEFAULT_HOST_PINNED_MAX_BYTES
    host_segment_bytes: int = DEFAULT_HOST_SEGMENT_BYTES


@dataclass(frozen=True)
class PolicyDocument:
    """Parsed policy: default plan, module scopes, and runtime options."""

    default_plan: PolicyPlan
    rules: tuple[PolicyRule, ...]
    runtime: PolicyRuntime


def load_policy_document(path: str | Path) -> PolicyDocument:
    """Load and parse a UAM policy YAML file.

    Raises:
        ImportError: ``pyyaml`` is not installed.
        ValueError: malformed YAML or a schema violation.
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is present in CI
        raise ImportError("PyYAML is required to load UAM policy files; install pyyaml") from exc

    with open(path, "r", encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid UAM policy YAML ({path}): {exc}") from exc
    return parse_policy_document(_extract_plan_document(data))


def _extract_plan_document(data: Any) -> Any:
    """Unwrap ``memory.uam_plan`` from a training YAML, if present."""
    if not isinstance(data, Mapping) or "uam_plan" in data:
        return data
    memory = data.get("memory")
    if isinstance(memory, Mapping) and "uam_plan" in memory:
        return {"uam_plan": memory["uam_plan"]}
    return data


def parse_policy_document(config: Any) -> PolicyDocument:
    """Parse a wrapped ``uam_plan`` or a bare plan mapping."""
    if not isinstance(config, Mapping):
        raise ValueError("UAM policy root must be a mapping")

    if "uam_plan" in config:
        _reject_unknown_fields(config, {"uam_plan", "config"}, where="root")
        plan = config["uam_plan"]
        if not isinstance(plan, Mapping):
            raise ValueError("UAM policy 'uam_plan' must be a mapping")
        root_config = config.get("config")
        plan_config = plan.get("config")
        if root_config is not None and plan_config is not None:
            raise ValueError("UAM policy 'config' must be declared once")
        runtime_raw = plan_config if plan_config is not None else root_config
    else:
        _reject_unknown_fields(config, {"config", *_STRATEGY_SECTIONS}, where="root")
        plan = {key: config[key] for key in _STRATEGY_SECTIONS if key in config}
        runtime_raw = config.get("config")

    _reject_unknown_fields(plan, {"config", *_STRATEGY_SECTIONS}, where="'uam_plan'")

    return PolicyDocument(
        default_plan=PolicyPlan(strategy="keep", backend="local"),
        rules=tuple(_parse_sections(plan)),
        runtime=_parse_runtime(runtime_raw),
    )


def _parse_sections(plan: Mapping[str, Any]) -> list[PolicyRule]:
    rules: list[PolicyRule] = []
    seen_patterns: set[str] = set()
    for strategy in _STRATEGY_SECTIONS:
        section = plan.get(strategy)
        if section is None:
            continue
        if not isinstance(section, Mapping):
            raise ValueError(f"uam_plan.{strategy} must be a mapping")
        _reject_unknown_fields(section, {"config", "apply_modules"}, where=f"uam_plan.{strategy}")

        defaults = section.get("config")
        if defaults is None:
            defaults = {}
        if not isinstance(defaults, Mapping):
            raise ValueError(f"uam_plan.{strategy}.config must be a mapping")
        _reject_unknown_fields(
            defaults,
            _SECTION_CONFIG_KEYS[strategy],
            where=f"uam_plan.{strategy}.config",
        )

        modules = section.get("apply_modules")
        if not isinstance(modules, Mapping) or not modules:
            raise ValueError(f"uam_plan.{strategy}.apply_modules must be a non-empty mapping")

        for pattern, overrides in modules.items():
            where = f"uam_plan.{strategy}.apply_modules[{pattern!r}]"
            pattern = _require_non_empty_str(pattern, field=where)
            _validate_scope_pattern(pattern, where=where)
            if pattern in seen_patterns:
                raise ValueError(f"duplicate UAM policy module pattern: {pattern!r}")
            seen_patterns.add(pattern)

            if overrides is None:
                overrides = {}
            if not isinstance(overrides, Mapping):
                raise ValueError(f"{where} must be a mapping")
            _reject_unknown_fields(overrides, _SECTION_CONFIG_KEYS[strategy], where=where)

            options = {**defaults, **overrides}
            rules.append(
                PolicyRule(
                    module=pattern,
                    plan=_plan_for_section(strategy, options, where=where),
                    min_bytes=_parse_byte_size(options.get("min_bytes", 0), field_name=f"{where}.min_bytes"),
                )
            )
    return rules


def _plan_for_section(
    strategy: str,
    options: Mapping[str, Any],
    *,
    where: str,
) -> PolicyPlan:
    if strategy == "keep":
        return PolicyPlan(strategy="keep", backend="local")

    if strategy == "recompute":
        return PolicyPlan(
            strategy="recompute",
            early_stop=_parse_bool(options.get("early_stop", False), field=f"{where}.early_stop"),
            offload_inputs=_parse_bool(options.get("offload_inputs", False), field=f"{where}.offload_inputs"),
            with_output=_parse_bool(options.get("with_output", False), field=f"{where}.with_output"),
        )

    if strategy == "offload":
        backend = options.get("backend", "cpu")
        if backend not in _OFFLOAD_BACKENDS:
            raise ValueError(f"{where}.backend must be one of {sorted(_OFFLOAD_BACKENDS)}, got {backend!r}")
        return PolicyPlan(strategy="offload", backend=backend)

    raise ValueError(f"{where}: unsupported strategy {strategy!r}")


def _validate_scope_pattern(pattern: str, *, where: str) -> None:
    if pattern == "**":
        return
    segments = pattern.split(".")
    if any(not segment for segment in segments):
        raise ValueError(f"{where}: scope pattern must not contain empty segments")
    if any("**" in segment for segment in segments):
        raise ValueError(f"{where}: '**' is only supported as a whole-pattern global scope")


def _parse_byte_size(value: object, *, field_name: str) -> int:
    """Convert policy sizes using powers of 1024. Bare integers denote MB."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value * _BYTES_PER_UNIT["MB"]
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([0-9]+)\s*([A-Za-z]+)\s*", value)
        if match and match.group(2) in _BYTES_PER_UNIT:
            return int(match.group(1)) * _BYTES_PER_UNIT[match.group(2)]
    units = ", ".join(_BYTES_PER_UNIT)
    raise ValueError(f"{field_name} must be a non-negative integer in MB or a size string with one of {units}")


def _parse_runtime(raw: Any) -> PolicyRuntime:
    if raw is None:
        return PolicyRuntime()
    if not isinstance(raw, Mapping):
        raise ValueError("UAM policy 'config' must be a mapping")
    _reject_unknown_fields(
        raw,
        {
            "prefetch_distance",
            "keep_last_layer",
            "discard_timing",
            "host",
        },
        where="'config'",
    )

    host = raw.get("host")
    if host is None:
        host = {}
    if not isinstance(host, Mapping):
        raise ValueError("UAM policy 'config.host' must be a mapping")
    _reject_unknown_fields(host, {"allow_pageable", "chunk_bytes", "pinned_pool"}, where="'config.host'")
    raw_chunk = host.get("chunk_bytes", DEFAULT_HOST_CHUNK_MB)
    chunk_bytes = None
    if raw_chunk not in (None, "max"):
        chunk_bytes = _parse_byte_size(raw_chunk, field_name="config.host.chunk_bytes")
    pool_path = "config.host.pinned_pool"
    pinned_pool = host.get("pinned_pool", {})
    if not isinstance(pinned_pool, Mapping):
        raise ValueError(f"UAM policy '{pool_path}' must be a mapping")
    _reject_unknown_fields(pinned_pool, {"max_bytes", "segment_bytes"}, where=f"'{pool_path}'")
    max_bytes: int | None = DEFAULT_HOST_PINNED_MAX_BYTES
    if "max_bytes" in pinned_pool:
        raw_max = pinned_pool["max_bytes"]
        max_bytes = None if raw_max is None else _parse_byte_size(raw_max, field_name=f"{pool_path}.max_bytes")
    segment_bytes = DEFAULT_HOST_SEGMENT_BYTES
    if "segment_bytes" in pinned_pool:
        segment_bytes = _parse_byte_size(pinned_pool["segment_bytes"], field_name=f"{pool_path}.segment_bytes")

    return PolicyRuntime(
        prefetch_distance=raw.get("prefetch_distance", 1),
        keep_last_layer=raw.get("keep_last_layer", 1),
        discard_timing=raw.get("discard_timing", "layer_end"),
        allow_pageable_offload=host.get("allow_pageable", False),
        host_chunk_bytes=chunk_bytes,
        host_pinned_max_bytes=max_bytes,
        host_segment_bytes=segment_bytes,
    )


def _parse_bool(raw: Any, *, field: str) -> bool:
    if not isinstance(raw, bool):
        raise ValueError(f"{field} must be a boolean")
    return raw


def _require_non_empty_str(raw: Any, *, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return raw


def _reject_unknown_fields(
    mapping: Mapping[str, Any],
    allowed: set[str],
    *,
    where: str,
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unsupported UAM policy field(s) at {where}: {unknown}; allowed fields: {sorted(allowed)}")
