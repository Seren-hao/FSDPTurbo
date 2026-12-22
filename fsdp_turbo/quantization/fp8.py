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

"""Configuration and filters for conventional rowwise and blockwise FP8 training."""

from typing import TYPE_CHECKING, Callable, Literal

from torch import nn

if TYPE_CHECKING:
    from torchao.fp8 import FP8GMMConfig, FP8LinearConfig

    from fsdp_turbo.fsdp_turbo_config import QuantizeConfig


def get_fp8_linear_config_and_filter(
    plan: "QuantizeConfig", recipe: Literal["rowwise", "blockwise"]
) -> tuple["FP8LinearConfig", Callable[[nn.Module, str], bool]]:
    """Build the FP8 Linear configuration and module filter without modifying the model."""
    from torchao.fp8 import FP8LinearConfig, module_filter_fn

    config = FP8LinearConfig(
        recipe=recipe,
        round_scales_to_power_of_2=(plan.extra_args or {}).get("round_scales_to_power_of_2", True),
    )
    filter_fn = module_filter_fn(config, plan.quant_apply_modules or (), plan.quant_ignored_modules or ())
    return config, filter_fn


def get_fp8_moe_config_and_filter(
    plan: "QuantizeConfig", recipe: Literal["rowwise", "blockwise"]
) -> tuple["FP8GMMConfig", Callable[[nn.Module, str], bool]]:
    """Build the FP8 expert configuration and module filter without modifying the model."""
    from torchao.fp8 import FP8GMMConfig, moe_filter_fn

    config = FP8GMMConfig(recipe=recipe)
    filter_fn = moe_filter_fn(plan.quant_apply_modules or (), plan.quant_ignored_modules or ())
    return config, filter_fn
