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

import pytest
from torch import nn

from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, QuantizationConfig, QuantizeConfig
from fsdp_turbo.quantization import apply_quantization_plan


@pytest.mark.parametrize(
    "options, rounded",
    [({}, True), ({"round_scales_to_power_of_2": True}, True), ({"round_scales_to_power_of_2": False}, False)],
)
def test_rowwise_linear_scale_policy(options: dict[str, bool], rounded: bool) -> None:
    """Keep per-token activation scaling independent of scale rounding."""
    pytest.importorskip("torchao_ascend")
    from torchao.float8.config import ScalingGranularity

    unselected = nn.Linear(32, 32)
    model = nn.Sequential(nn.Linear(32, 32), unselected)
    plan = QuantizeConfig(
        quant_recipe="rowwise",
        converters=["quantize.linear.fp8_rowwise"],
        quant_apply_modules=["0"],
        extra_args=options,
    )
    apply_quantization_plan(model, plan)
    config = model[0].config
    assert config.cast_config_input.scaling_granularity is ScalingGranularity.AXISWISE
    assert config.cast_config_weight.scaling_granularity is ScalingGranularity.AXISWISE
    assert config.round_scales_to_power_of_2 is rounded
    assert model[1] is unselected


def test_rowwise_scale_validation_only_for_active_recipe() -> None:
    """Ignore stale Rowwise options for BF16 and reject strings for active quantization."""
    plan = QuantizeConfig(
        converters=["quantize.linear.fp8_rowwise"],
        extra_args={"round_scales_to_power_of_2": "false"},
    )
    FSDPTurboConfig(quantization=QuantizationConfig(quantization_plan=plan))
    plan.quant_recipe = "rowwise"
    with pytest.raises(ValueError, match="round_scales_to_power_of_2"):
        FSDPTurboConfig(quantization=QuantizationConfig(quantization_plan=plan))
