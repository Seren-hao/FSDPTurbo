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

"""DeepSeek-V4.1 selects clipped activation through the operator registry."""

from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.models.deepseek.deepseek_v41 import activation, adapter
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs


@pytest.mark.parametrize("backend", ["eager", "ascendc", None, "omitted"])
@pytest.mark.parametrize("from_model_args", [False, True])
def test_backend_config_is_forwarded_without_boolean_switch(monkeypatch, backend, from_model_args):
    ops = {} if backend == "omitted" else {"clipped_swiglu": backend}
    original = dict(ops)
    args = ModelArgs(n_layers=1, compress_ratios=(1,), n_mtp_layers=0, ops=ops if from_model_args else {})
    monkeypatch.setattr(adapter, "_build_deepseek_v41_model", lambda model_args, **kwargs: model_args)
    selected = adapter.build_deepseek_v41_model(
        model_args=args,
        ops=None if from_model_args else ops,
    )
    assert not hasattr(selected, "use_fused_clipped_swiglu")
    assert selected.ops.get("clipped_swiglu") == ops.get("clipped_swiglu")
    assert ops == original
    assert not hasattr(args, "use_fused_clipped_swiglu")


@pytest.mark.parametrize("limit", [1.0, 7.0])
def test_limited_swiglu_dispatches_all_positive_limits(monkeypatch, limit):
    packed = torch.tensor([[-2.0, 1.0, 2.0, -1.0, -2.0, -1.0, 1.0, 2.0]])
    clipped = Mock(return_value=object())
    monkeypatch.setattr(activation, "clipped_swiglu", clipped)
    result = activation.limited_swiglu(packed, limit)
    assert result is clipped.return_value
    clipped.assert_called_once_with(packed, limit)


@pytest.mark.parametrize("backend", ["eager", "ascendc", None])
def test_shared_native_and_ep_experts_use_registry(monkeypatch, backend):
    from fsdp_turbo.distributed.expert_parallel.dispatcher import experts_computation
    from fsdp_turbo.models.deepseek.deepseek_v41.experts import DeepSeekV41Experts
    from fsdp_turbo.models.deepseek.deepseek_v41.layers import Expert
    from fsdp_turbo.ops import registry
    from fsdp_turbo.ops.clipped_swiglu.clipped_swiglu_eager import clipped_swiglu_eager

    calls = []

    def implementation(name):
        def activate(*args, **kwargs):
            calls.append(name)
            return clipped_swiglu_eager(*args, **kwargs)

        return activate

    # Test backend selection on CPU without substituting the model entry points.
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY,
        "clipped_swiglu",
        {name: {"*": implementation(name)} for name in ("eager", "ascendc")},
    )
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"clipped_swiglu": backend})
    experts = DeepSeekV41Experts(1, 8, 4, swiglu_limit=1.0, dtype=torch.float32)
    shared = Expert(4, 4, swiglu_limit=1.0, dtype=torch.float32)
    with torch.no_grad():
        shared.w2.weight.copy_(torch.eye(4))
        experts.gate_up_proj[0].copy_(torch.eye(8))
        experts.down_proj[0].copy_(torch.cat((torch.eye(4), torch.zeros(4, 4))))
    packed = torch.randn(3, 8, requires_grad=True)
    baseline = packed.detach().clone().requires_grad_()
    routed = experts(packed, torch.zeros(3, 1, dtype=torch.long), torch.ones(3, 1))[..., :4]
    ep_output = experts_computation(
        packed,
        torch.tensor([3]),
        experts.gate_up_proj,
        experts.down_proj,
        fused=False,
        act_limit=experts.limit,
        weight_owner=experts,
    )[..., :4]
    gate, up = packed.chunk(2, dim=-1)
    shared_output = shared.output_projection(gate, up, torch.float32)
    expected = clipped_swiglu_eager(baseline, 1.0)
    torch.testing.assert_close(routed, expected)
    torch.testing.assert_close(ep_output, expected)
    torch.testing.assert_close(shared_output, expected)
    (routed + ep_output + shared_output).sum().backward()
    (expected * 3).sum().backward()
    torch.testing.assert_close(packed.grad, baseline.grad)
    assert calls == ["eager" if backend == "eager" else "ascendc"] * 3
    assert not hasattr(experts, "use_fused_clipped_swiglu")
    assert not hasattr(shared, "use_fused_clipped_swiglu")
