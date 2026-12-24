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

"""Check HiFloat8 selection and expert routing independently of NPU numerics."""

from unittest.mock import patch
from weakref import ref

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from fsdp_turbo.distributed.expert_parallel.dispatcher import experts_computation
from fsdp_turbo.fsdp_turbo_config import (
    DistributedConfig,
    EPPlanConfig,
    FSDPTurboConfig,
    QuantizationConfig,
    QuantizeConfig,
)
from fsdp_turbo.quantization import apply_quantization_plan
from fsdp_turbo.quantization.hifloat8 import HiFloat8Experts


def _plan(*converters: str) -> QuantizeConfig:
    return QuantizeConfig(
        quant_recipe="hifloat8",
        converters=list(converters),
        quant_apply_modules=["layers.{0-1}"],
        quant_ignored_modules=["layers.1"],
        extra_args={"input_dst_type_max": 15, "weight_dst_type_max": 15, "grad_dst_type_max": 224},
    )


def test_hifloat8_config() -> None:
    plan = _plan("quantize.linear.hifloat8", "quantize.moe.hifloat8")
    FSDPTurboConfig(quantization=QuantizationConfig(plan))
    assert not plan.enable_fsdp_low_precision_all_gather
    assert not plan._recompute_aware
    ep = EPPlanConfig(apply_modules=["layers.0.experts"], dispatcher="all2all")
    distributed = DistributedConfig(expert_parallel_size=2, ep_plan=ep)
    FSDPTurboConfig(distributed=distributed, quantization=QuantizationConfig(plan))
    plan.quant_recipe = None
    apply_quantization_plan(nn.Linear(2, 2), plan)


@pytest.mark.parametrize(
    ("ep_plan", "message"),
    [
        (None, "apply_modules"),
        (EPPlanConfig(apply_modules=["layers.0.experts"], dispatcher="allgather"), "all2all"),
        (EPPlanConfig(apply_modules=["layers.0.experts"], dispatcher="all2all", enable_ep_balance=True), "balance"),
    ],
)
def test_hifloat8_invalid_ep(ep_plan: EPPlanConfig | None, message: str) -> None:
    distributed = DistributedConfig(expert_parallel_size=2, ep_plan=ep_plan)
    with pytest.raises(ValueError, match=message):
        FSDPTurboConfig(distributed=distributed, quantization=QuantizationConfig(_plan("quantize.moe.hifloat8")))


@pytest.mark.parametrize("converters", [[], ["quantize.linear.mx", "quantize.moe.hifloat8"]])
def test_hifloat8_invalid_converters(converters: list[str]) -> None:
    with pytest.raises(ValueError, match="HiFloat8"):
        FSDPTurboConfig(quantization=QuantizationConfig(_plan(*converters)))


def test_hifloat8_linear_selection() -> None:
    pytest.importorskip("torchao_ascend")
    from torchao.hifloat8 import HiFloat8Linear

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Sequential(nn.Linear(32, 32)) for _ in range(3)])
    model.lm_head = nn.Linear(32, 32)
    plan = _plan("quantize.linear.hifloat8")
    plan.extra_args["compute_dtype"] = "bfloat16"
    weight = model.layers[0][0].weight
    apply_quantization_plan(model, plan)
    linear = model.layers[0][0]
    assert isinstance(linear, HiFloat8Linear)
    assert linear.weight is weight
    assert linear.config.compute_dtype == torch.bfloat16
    assert linear.config.grad_dst_type_max == 224
    assert type(model.layers[1][0]) is type(model.layers[2][0]) is type(model.lm_head) is nn.Linear
    plan.extra_args["weight_dst_type_max"] = 0
    with pytest.raises(ValueError, match="weight_dst_type_max"):
        apply_quantization_plan(model, plan)
    with pytest.raises(RuntimeError, match="matched 0"):
        apply_quantization_plan(model, _plan("quantize.moe.hifloat8"))


def _reference_gmm(inputs, weight, offsets, trans_b):
    assert trans_b and offsets.dtype == torch.int64
    counts = offsets.diff(prepend=offsets.new_zeros(1))
    return torch.cat([F.linear(x, w) for x, w in zip(inputs.split(counts.tolist()), weight, strict=True)])


class _ClippedExperts(nn.Module):
    limit = 0.5

    def apply_expert_activation(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)


def _experts(expert_type: type[nn.Module] = nn.Module) -> nn.Module:
    experts = expert_type()
    experts.gate_up_proj = nn.Parameter(torch.randn(3, 8, 6))
    experts.down_proj = nn.Parameter(torch.randn(3, 6, 4))
    experts.act_fn = F.silu
    return experts


def test_hifloat8_expert_conversion() -> None:
    pytest.importorskip("torchao_ascend")
    from torchao.hifloat8 import HiFloat8GMM, HiFloat8GMMConfig
    from torchao.quantization import quantize_

    model = nn.Module()
    model.layers = nn.ModuleList([nn.ModuleDict({"experts": _experts()}) for _ in range(2)])
    ignored = model.layers[1].experts
    before = dict(model.named_parameters())
    with patch("torchao.quantization.quantize_", wraps=quantize_) as convert:
        apply_quantization_plan(model, _plan("quantize.moe.hifloat8"))
    convert.assert_called_once()
    assert isinstance(convert.call_args.args[1], HiFloat8GMMConfig)
    assert model.layers[1].experts is ignored
    converted = model.layers[0].experts
    assert isinstance(converted.gmm, HiFloat8GMM)
    assert converted._quant_config is converted.gmm.config
    assert converted.gmm.config.weight_dst_type_max == 15
    assert dict(model.named_parameters()) == before
    assert model.state_dict().keys() == before.keys()


def test_hifloat8_rejects_unsupported_expert_layout() -> None:
    experts = _experts()
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.mT)
    with pytest.raises(ValueError, match="gate_up_proj"):
        HiFloat8Experts(experts, nn.Module())


@pytest.mark.parametrize("expert_type", [nn.Module, _ClippedExperts])
@pytest.mark.parametrize("empty", [False, True])
def test_hifloat8_expert_routing_and_gradients(empty: bool, expert_type: type[nn.Module]) -> None:
    experts = _experts(expert_type)
    converted = HiFloat8Experts(experts, nn.Module())
    indices = torch.tensor([[2, 0], [0, 2], [2, 0]])[: 0 if empty else 3]
    inputs = torch.randn(len(indices), 6, requires_grad=True)
    probs = torch.rand(indices.shape, requires_grad=True)
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=None),
        patch.object(converted.gmm, "forward", side_effect=_reference_gmm) as gmm,
    ):
        output = converted(inputs, indices, probs)
    assert gmm.call_count == 2
    for call in gmm.call_args_list:
        assert call.args[2].tolist() == [len(indices), len(indices), 2 * len(indices)]
    variables = (inputs, probs, experts.gate_up_proj, experts.down_proj)
    grads = torch.autograd.grad(output.sum(), variables)
    if empty:
        assert output.shape == inputs.shape
        assert all(torch.count_nonzero(grad) == 0 for grad in grads)
        return

    gate_up = torch.einsum("th,tkih->tki", inputs, experts.gate_up_proj[indices])
    gate, up = gate_up.chunk(2, dim=-1)
    activated = experts.apply_expert_activation(gate_up) if expert_type is _ClippedExperts else F.silu(gate) * up
    expected = torch.einsum("tki,tkhi,tk->th", activated, experts.down_proj[indices], probs)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(grads, torch.autograd.grad(expected.sum(), variables))


@pytest.mark.parametrize("expert_type", [nn.Module, _ClippedExperts])
@pytest.mark.parametrize("counts", [[2, 0, 1], [0, 0, 0]])
def test_hifloat8_ep_experts_computation(counts: list[int], expert_type: type[nn.Module]) -> None:
    experts = _experts(expert_type)
    experts.act_fn = torch.sigmoid
    gmm = nn.Module()
    gmm.config = object()
    converted = HiFloat8Experts(experts, gmm)
    local = _experts()
    inputs = torch.randn(sum(counts), 6, requires_grad=True)
    with patch.object(gmm, "forward", side_effect=_reference_gmm) as project:
        output = experts_computation(
            inputs,
            torch.tensor(counts, dtype=torch.int32),
            local.gate_up_proj,
            local.down_proj,
            fused=False,
            quant_config=converted._quant_config,
            weight_owner=converted,
        )
    assert project.call_count == 2
    ids = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    gate_up = torch.einsum("th,tih->ti", inputs, local.gate_up_proj[ids])
    gate, up = gate_up.chunk(2, dim=-1)
    activated = experts.apply_expert_activation(gate_up) if expert_type is _ClippedExperts else torch.sigmoid(gate) * up
    expected = torch.einsum("td,thd->th", activated, local.down_proj[ids])
    variables = (inputs, local.gate_up_proj, local.down_proj)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), variables), torch.autograd.grad(expected.sum(), variables)
    )


def test_hifloat8_custom_activation_receives_full_projection() -> None:
    experts = _experts()
    experts.act_fn = nn.GLU(dim=-1)
    experts._apply_activation = experts.act_fn
    inputs = torch.randn(3, 8, requires_grad=True)
    converted = HiFloat8Experts(experts, nn.Module())
    actual = converted.apply_expert_activation(inputs)
    expected = experts._apply_activation(inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs))


def test_hifloat8_gate_callback_does_not_retain_unsharded_weights() -> None:
    class Experts(nn.Module):
        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim=-1)
            return gate * torch.sigmoid(self.alpha * gate) * (up + 1)

    experts = _experts(Experts)
    del experts.act_fn
    experts.alpha = 1.7
    inputs = torch.randn(3, 8)
    expected = experts._apply_gate(inputs)
    original_weight = ref(experts.gate_up_proj)
    converted = HiFloat8Experts(experts, nn.Module())
    assert converted.gate_up_proj is experts.gate_up_proj
    del experts
    converted.gate_up_proj = nn.Parameter(converted.gate_up_proj[:1].detach().clone())
    assert original_weight() is None
    torch.testing.assert_close(converted.apply_expert_activation(inputs), expected)


@pytest.mark.parametrize("attribute", ["limit", "alpha", "swiglu_limit", "swiglu_alpha"])
def test_hifloat8_rejects_ambiguous_activation(attribute: str) -> None:
    experts = _experts()
    setattr(experts, attribute, 1.5)
    with pytest.raises(ValueError, match="apply_expert_activation"):
        HiFloat8Experts(experts, nn.Module())
