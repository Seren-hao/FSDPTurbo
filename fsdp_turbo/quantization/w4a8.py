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

"""Configure W4A8 QAT and expert weight communication through torchao-ascend."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fsdp_turbo.utils.str_match import module_name_match

if TYPE_CHECKING:
    from torch import nn

    from fsdp_turbo.fsdp_turbo_config import EPPlanConfig, QuantizeConfig


def _validate_experts(
    experts: dict[str, nn.Module], ep_plan: EPPlanConfig | None, ep_size: int, efsdp_size: int
) -> None:
    if ep_plan is None or min(ep_size, efsdp_size) <= 1:
        raise ValueError("W4A8 low-precision all-gather requires an EP plan, EP > 1 and E-FSDP > 1.")

    # Prepare sees global weights. Only the E-FSDP ranks participate in each gather.
    shard_count = ep_size * efsdp_size
    for name, module in experts.items():
        for group, patterns in (("EP", ep_plan.apply_modules), ("E-FSDP", ep_plan.apply_efsdp_modules)):
            if not any(module_name_match(pattern, name) for pattern in patterns):
                raise ValueError(f"W4A8 low-precision all-gather requires {group} for {name}.")
        num_experts = getattr(module, "num_experts", None)
        for attr in ("gate_up_proj", "down_proj"):
            projection = getattr(module, attr)
            weight = getattr(projection, "weight", projection)
            count, rows, cols = weight.shape
            if num_experts is None:
                num_experts = count
            if count != num_experts:
                raise ValueError(f"{name}.{attr} has {count} experts, expected {num_experts}.")
            if count == 0 or count % shard_count:
                raise ValueError(
                    f"{name}.{attr} has {count} experts, which must be divisible by "
                    f"EP ({ep_size}) * E-FSDP ({efsdp_size})."
                )
            if rows % 32 or cols % 32:
                raise ValueError(f"{name}.{attr} requires both matrix dimensions to be multiples of 32.")


def apply_w4a8_plan(
    model: nn.Module, plan: QuantizeConfig, *, ep_plan: EPPlanConfig | None, ep_size: int, efsdp_size: int
) -> None:
    """Apply W4A8 QAT in place before EP partitions the experts.

    Raise on an empty prepare selection or incompatible expert sharding.
    Explicit low-precision communication must not silently fall back to JIT.
    """
    from torchao.quantization import quantize_
    from torchao.w4a8 import W4A8QATConfig, w4a8_moe_filter

    extra = plan.extra_args or {}
    communication_format = plan.w4a8_lp_ag_format if plan.enable_fsdp_low_precision_all_gather else None
    lp_ag_args = {}
    if communication_format is not None:
        lp_ag_args = dict(
            enable_lp_all_gather=True,
            w4a8_lp_ag_format=communication_format,
            fsdp_world_size=efsdp_size,
            fsdp_low_precision_all_gather_mode=plan.fsdp_low_precision_all_gather_mode,
        )
    config = W4A8QATConfig(
        block_size=plan.block_size,
        quantize_weights=extra.get("quantize_weights", True),
        step=extra.get("w4a8_step", "prepare"),
        **lp_ag_args,
    )
    config._recompute_aware = plan._recompute_aware and communication_format != "mxfp4"
    matches = w4a8_moe_filter(*(plan.quant_apply_modules or []))
    experts = {name: module for name, module in model.named_modules() if matches(module, name)}
    if config.step == "prepare" and not experts:
        raise RuntimeError(
            "quantize.moe.w4a8 patched 0 modules; check quant_apply_modules "
            "patterns and the fused gate_up_proj/down_proj layout."
        )
    if communication_format is not None:
        _validate_experts(experts, ep_plan, ep_size, efsdp_size)
    quantize_(model, config, filter_fn=lambda module, fqn: fqn in experts)
