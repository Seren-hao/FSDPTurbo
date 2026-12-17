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

import warnings
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase

import torch
from torch.distributed.fsdp import FSDPModule

from ..activation.base import (
    ActivationBlueprint,
    get_strategy_spec,
)
from ..config import ActivationRule, UnifiedActivationConfig
from ..utils.enums import ActivationStrategy, DiscardTiming


PatternMatcher = Callable[[str, str], bool]
"""Module-path matcher: ``(pattern, module_path) -> bool``."""


def default_match(pattern: str, module_path: str) -> bool:
    """Match a module path against an fnmatch pattern."""
    return fnmatchcase(module_path, pattern)


@dataclass(frozen=True)
class CheckpointBlueprint:
    """Native checkpoint options and optional Host input policy for a region root."""

    early_stop: bool = False
    input_host_blueprint: ActivationBlueprint | None = None
    has_skipregions: bool = False
    with_output: bool = False


@dataclass(frozen=True)
class ModulePolicy:
    """One compiled decision shared by capture, hook installation and validation."""

    strategy: ActivationStrategy
    activation_blueprint: ActivationBlueprint
    checkpoint: CheckpointBlueprint | None = None
    checkpoint_root: str | None = None
    skipregion: str | None = None


class ActivationBlueprintResolver:
    """Resolve module policy and activation blueprints."""

    def __init__(
        self,
        config: UnifiedActivationConfig,
        *,
        matcher: PatternMatcher | None = None,
    ) -> None:
        """Create an empty blueprint cache and policy resolver."""
        self._config = config
        self._matcher = matcher or default_match
        self._policies: dict[str, ModulePolicy] = {}
        self._layer_set: set[str] = set()
        self._resident_layer_ids: set[str] = set()
        self._module_roles: dict[torch.nn.Module, tuple[object, ...]] = {}
        self._has_host = False
        self._has_outputs = False

    def configure_layers(self, layer_paths: tuple[str, ...]) -> None:
        """Add layer roots and mark the trailing resident layers."""
        self._layer_set.update(layer_paths)
        count = self._config.keep_last_layer
        if count > 0 and layer_paths:
            self._resident_layer_ids.update(layer_paths[-count:])

    def is_layer_root(self, module_path: str) -> bool:
        """Return whether ``module_path`` is a configured layer root."""
        return module_path in self._layer_set

    def layer_id_for_module(self, module_path: str) -> str:
        """Return the containing configured layer root for ``module_path``."""
        parts = module_path.split(".")
        for end in range(len(parts), 0, -1):
            prefix = ".".join(parts[:end])
            if prefix in self._layer_set:
                return prefix
        return module_path

    def resolve_layer_paths(
        self,
        model: torch.nn.Module,
        patterns: Sequence[str],
        *,
        infer: bool = False,
    ) -> tuple[str, ...]:
        """Resolve layer roots, inferring them from scopes or model structure."""
        if not patterns and infer:
            patterns = self._infer_scope_layer_patterns()
            if not patterns:
                return self._infer_structural_layer_paths(model)
        if not patterns:
            return ()
        named_modules = [(name, module) for name, module in model.named_modules() if name]
        matched = {
            name for name, _module in named_modules if any(self._match_scope(pattern, name) for pattern in patterns)
        }
        if not matched:
            raise ValueError(f"layer_patterns {tuple(patterns)!r} matched no module in {model.__class__.__name__}")
        roots: list[str] = []
        for name, _module in named_modules:
            if name not in matched:
                continue
            parts = name.split(".")
            if any(".".join(parts[:end]) in matched for end in range(1, len(parts))):
                continue
            roots.append(name)
        return tuple(roots)

    def _infer_scope_layer_patterns(self) -> tuple[str, ...]:
        """Derive layer-root patterns from the first numeric scope segment."""
        prefixes: list[str] = []
        for rule in self._config.rules:
            segments = rule.module_pattern.split(".")
            for index, segment in enumerate(segments):
                if segment == "**":
                    break
                if segment == "{*}" or (segment.startswith("{") and segment.endswith("}")) or segment.isdigit():
                    prefixes.append(".".join(segments[: index + 1]))
                    break
        wildcard = [prefix for prefix in prefixes if "{" in prefix]
        selected = wildcard or prefixes
        return tuple(dict.fromkeys(selected))

    def _infer_structural_layer_paths(
        self,
        model: torch.nn.Module,
    ) -> tuple[str, ...]:
        """Use the shallowest numeric module container as the layer list."""
        candidates: list[tuple[str, list[str]]] = []
        for name, module in model.named_modules():
            children = list(module.named_children())
            if len(children) < 2:
                continue
            child_names = [child_name for child_name, _ in children]
            if not all(child_name.isdigit() for child_name in child_names):
                continue
            candidates.append((name, child_names))
        if not candidates:
            return ()
        min_depth = min(len(name.split(".")) if name else 0 for name, _ in candidates)
        shallow = [
            candidate for candidate in candidates if (len(candidate[0].split(".")) if candidate[0] else 0) == min_depth
        ]
        name, child_names = max(shallow, key=lambda item: (len(item[1]), item[0]))
        return tuple(f"{name}.{child_name}" if name else child_name for child_name in child_names)

    def prepare_model(
        self,
        model: torch.nn.Module,
        layer_patterns: Sequence[str] | None = None,
        *,
        collective_modules: Collection[torch.nn.Module] = (),
    ) -> None:
        """Prepare and validate model policies before installing any hooks."""
        patterns = tuple(self._config.layer_patterns if layer_patterns is None else layer_patterns)
        self.configure_layers(self.resolve_layer_paths(model, patterns, infer=layer_patterns is None and not patterns))
        modules = list(model.named_modules(remove_duplicate=False))
        self._prepare_policies(modules, set(collective_modules))
        self._validate_module_bindings(modules)
        if (
            self._has_host
            and self._config.discard_timing is DiscardTiming.LAYER_END
            and not any(self.is_visible_layer(path) for path, _ in modules)
        ):
            warnings.warn(
                "no visible layer roots; remaining Host activations will be discarded at forward end",
                UserWarning,
                stacklevel=3,
            )

    def _prepare_policies(
        self, modules: Sequence[tuple[str, torch.nn.Module]], collectives: set[torch.nn.Module]
    ) -> None:
        """Compile region roots before their descendants' ordinary Host policies."""
        for rule in self._config.rules:
            if rule.strategy is ActivationStrategy.RECOMPUTE and not (
                rule.module_pattern == "**" or any(self._match_scope(rule.module_pattern, path) for path, _ in modules)
            ):
                raise ValueError(f"recompute scope {rule.module_pattern!r} matched no module")
        for path, module in modules:
            chain = self._scope_chain_by_depth(path)
            self._validate_recompute_regions(chain)
            rule = chain[-1] if chain else None
            policy = self._create_policy(path, rule)
            region = self._region_for(path)
            previous = self._policies.get(path)
            checkpoint = previous.checkpoint if previous is not None else None
            if policy.strategy is ActivationStrategy.RECOMPUTE and region is None:
                checkpoint = self._create_checkpoint_blueprint(policy.activation_blueprint, rule)
                self._has_outputs |= checkpoint.with_output
                region = path
            skipregion = None
            if region is not None and region != path and policy.strategy is not ActivationStrategy.RECOMPUTE:
                parent = self._policies[path.rpartition(".")[0]]
                skipregion = parent.skipregion or path
                root_policy = self._policies[region]
                self._policies[region] = replace(
                    root_policy, checkpoint=replace(root_policy.checkpoint, has_skipregions=True)
                )
            self._policies[path] = replace(policy, checkpoint=checkpoint, checkpoint_root=region, skipregion=skipregion)
            # A skipregion still runs its own pre-hooks, but not its children.
            if region is None or skipregion not in (None, path):
                continue
            root = self._policies[region]
            checkpoint = root.checkpoint
            collective = module in collectives
            if checkpoint.with_output and (collective or isinstance(module, FSDPModule)):
                kind = "collective" if collective else "FSDP"
                raise ValueError(f"with_output=True at {region!r} cannot replay {kind} module {path!r}")
            if collective and checkpoint.early_stop:
                self._policies[region] = replace(root, checkpoint=replace(checkpoint, early_stop=False))
        self._has_host = any(
            policy.activation_blueprint.strategy is ActivationStrategy.OFFLOAD_HOST
            or (policy.checkpoint is not None and policy.checkpoint.input_host_blueprint is not None)
            for policy in self._policies.values()
        )

    def _validate_module_bindings(self, modules: Sequence[tuple[str, torch.nn.Module]]) -> None:
        """Reject framework checkpoint overlaps and conflicting shared-module aliases."""
        for path, module in modules:
            decision = self._policies[path]
            blueprint = decision.activation_blueprint
            checkpoint = decision.checkpoint
            if getattr(module.forward, "__module__", "") == "fsdp_turbo.memory.recompute.recompute" and (
                decision.checkpoint_root is not None
                or any(
                    policy.checkpoint is not None and (not path or region.startswith(path + "."))
                    for region, policy in self._policies.items()
                )
            ):
                raise ValueError(f"UAM checkpoint overlaps framework recompute at {path!r}")
            policy = (
                decision.strategy,
                blueprint.layer_id if blueprint.strategy is ActivationStrategy.OFFLOAD_HOST else None,
                blueprint.discard_timing,
                blueprint.min_bytes,
                self.is_visible_layer(path),
                checkpoint,
            )
            previous = self._module_roles.get(module)
            if previous is not None and previous != policy:
                raise ValueError(f"shared module {path!r} has conflicting UAM policies or layer roles")
            self._module_roles[module] = policy

    def _region_for(self, module_path: str) -> str | None:
        parts = module_path.split(".") if module_path else []
        for end in range(len(parts), -1, -1):
            path = ".".join(parts[:end])
            policy = self._policies.get(path)
            if policy is not None and policy.checkpoint is not None:
                return path
        return None

    def should_track_module(self, module_path: str) -> bool:
        """Track checkpoint roots and ordinary modules, excluding region interiors."""
        policy = self._policies.get(module_path)
        region = policy.checkpoint_root if policy is not None else self._region_for(module_path)
        return region is None or region == module_path or (policy is not None and policy.skipregion is not None)

    def is_visible_layer(self, module_path: str) -> bool:
        """Return whether a configured layer is observable outside region interiors."""
        return self.is_layer_root(module_path) and self.should_track_module(module_path)

    def needs_hooks(self) -> bool:
        """Return whether native checkpoint or Host capture needs installation."""
        return self._has_host or any(policy.checkpoint is not None for policy in self._policies.values())

    def needs_activation_hooks(self) -> bool:
        """Return whether ordinary activations or checkpoint inputs use Host management."""
        return self._has_host

    def needs_output_capture(self) -> bool:
        """Return whether a checkpoint exposes reconstructible boundary outputs."""
        return self._has_outputs

    def should_prefetch_module(self, module_path: str) -> bool:
        """Install progress anchors on all visible layers when Host prefetch is enabled."""
        return self._config.prefetch_distance > 0 and self._has_host and self.is_visible_layer(module_path)

    def get_policy(self, module_path: str) -> ModulePolicy:
        """Return the compiled decision, resolving unregistered paths on demand."""
        policy = self._policies.get(module_path)
        if policy is None:
            policy = self._create_policy(module_path, self._select_rule(module_path))
            policy = replace(policy, checkpoint_root=self._region_for(module_path))
            self._policies[module_path] = policy
        return policy

    def _create_checkpoint_blueprint(
        self,
        blueprint: ActivationBlueprint,
        rule: ActivationRule,
    ) -> CheckpointBlueprint:
        if not rule.offload_inputs or blueprint.layer_id in self._resident_layer_ids:
            return CheckpointBlueprint(early_stop=rule.early_stop, with_output=rule.with_output)
        host_blueprint = replace(
            blueprint,
            strategy=ActivationStrategy.OFFLOAD_HOST,
            prefetchable=True,
            strategy_spec=get_strategy_spec(ActivationStrategy.OFFLOAD_HOST),
            is_checkpoint_dependency=True,
        )
        return CheckpointBlueprint(
            early_stop=rule.early_stop, input_host_blueprint=host_blueprint, with_output=rule.with_output
        )

    def _create_policy(self, module_path: str, rule: ActivationRule | None) -> ModulePolicy:
        """Compile strategy and Host metadata from one resolved scope."""
        strategy = rule.strategy if rule is not None else self._config.default_strategy
        timing = rule.discard_timing if rule is not None else self._config.discard_timing
        layer_id = self.layer_id_for_module(module_path)
        if timing is DiscardTiming.NEVER or (
            layer_id in self._resident_layer_ids and strategy is not ActivationStrategy.RECOMPUTE
        ):
            strategy = ActivationStrategy.KEEP
        activation_strategy = ActivationStrategy.KEEP if strategy is ActivationStrategy.RECOMPUTE else strategy
        spec = get_strategy_spec(activation_strategy)
        blueprint = ActivationBlueprint(
            strategy=activation_strategy,
            layer_id=layer_id,
            discard_timing=timing,
            min_bytes=rule.min_bytes if rule else 0,
            prefetchable=spec.prefetchable,
            strategy_spec=spec,
        )
        return ModulePolicy(strategy, blueprint)

    def _select_rule(self, module_path: str) -> ActivationRule | None:
        """Return the nearest matching scope; conflicting peers fail fast."""
        segments = module_path.split(".")
        for end in range(len(segments), 0, -1):
            prefix = ".".join(segments[:end])
            hits = self._scope_hits(prefix)
            if hits:
                self._require_consistent_scope(hits, module_path)
                return hits[0]
        return self._global_rule()

    def _global_rule(self) -> ActivationRule | None:
        """Return the ``**`` scope, the lowest-priority fallback."""
        for rule in self._config.rules:
            if rule.module_pattern == "**":
                return rule
        return None

    def _scope_hits(self, prefix: str) -> list[ActivationRule]:
        return [rule for rule in self._config.rules if self._match_scope(rule.module_pattern, prefix)]

    def _require_consistent_scope(
        self,
        hits: Sequence[ActivationRule],
        module_path: str,
    ) -> None:
        signatures = {
            (rule.strategy, rule.discard_timing, rule.min_bytes, rule.early_stop, rule.offload_inputs, rule.with_output)
            for rule in hits
        }
        if len(signatures) > 1:
            patterns = ", ".join(repr(rule.module_pattern) for rule in hits)
            raise ValueError(f"ambiguous UAM scope for module {module_path!r}: {patterns}")

    def _match_scope(self, pattern: str, module_path: str) -> bool:
        """Match one scope pattern segment-by-segment against a module path."""
        if pattern == "**":
            return False
        pattern_segments = pattern.split(".")
        path_segments = module_path.split(".")
        if len(pattern_segments) != len(path_segments):
            return False
        return all(
            self._matcher(pattern_segment, path_segment)
            for pattern_segment, path_segment in zip(pattern_segments, path_segments)
        )

    def _scope_chain_by_depth(self, module_path: str) -> list[ActivationRule]:
        """Return explicit scopes along a module path, outermost first."""
        chain: list[ActivationRule] = []
        global_rule = self._global_rule()
        if global_rule is not None:
            chain.append(global_rule)
        segments = module_path.split(".")
        for end in range(1, len(segments) + 1):
            prefix = ".".join(segments[:end])
            hits = self._scope_hits(prefix)
            if not hits:
                continue
            self._require_consistent_scope(hits, module_path)
            chain.append(hits[0])
        return chain

    def _validate_recompute_regions(self, chain: Sequence[ActivationRule]) -> None:
        """Reject a second recompute boundary anywhere inside an existing one."""
        region_rule = None
        for rule in chain:
            if rule.strategy is ActivationStrategy.RECOMPUTE:
                if region_rule is not None:
                    raise ValueError(
                        f"recompute regions cannot nest: {region_rule.module_pattern!r} contains {rule.module_pattern!r}"
                    )
                region_rule = rule
