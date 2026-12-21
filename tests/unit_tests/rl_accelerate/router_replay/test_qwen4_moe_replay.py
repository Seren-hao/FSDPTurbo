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
"""Qwen4 MoE gate selection and differentiable rollout replay."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fsdp_turbo.memory.recompute.recompute import (
    RecomputePlanConfig,
    recompute_modules,
    register_replay_context,
    unregister_replay_context,
)


class _Gates(nn.Module):
    def __init__(self, normalize: bool):
        super().__init__()
        pytest.importorskip("transformers.models.qwen4_moe")
        from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextTopKRouter

        config = SimpleNamespace(num_experts_per_tok=2, num_experts=4, hidden_size=4, norm_topk_prob=normalize)
        self.layers = nn.ModuleList([Qwen4MoeTextTopKRouter(config) for _ in range(2)])
        for gate in self.layers:
            with torch.no_grad():
                gate.weight.copy_(torch.eye(4))

    def forward(self, hidden_states):
        return [gate(hidden_states) for gate in self.layers]


def test_native_router_without_replay():
    gate = _Gates(True).layers[0]
    hidden = torch.tensor([[5.0, 2.0, 1.0, 0.0]])
    logits, scores, ids = gate(hidden)
    torch.testing.assert_close(logits, hidden)
    torch.testing.assert_close(ids, torch.tensor([[0, 1]]))
    torch.testing.assert_close(scores, hidden[:, :2].softmax(-1))


def _install(model):
    replay = pytest.importorskip("fsdp_turbo.rl_accelerate.router_replay")
    plan = replay.RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["layers.{*}"], num_experts=4)
    return replay.router_replay_modules(model, plan)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen4_gate_replay_and_native_fallback(normalize, dtype):
    model = _Gates(normalize).to(dtype)
    hidden = torch.tensor([[200, 2, 1, 0], [5, 4, 3, 2], [0, 2, 3, 1]], dtype=dtype)
    native = model(hidden)
    controller = _install(model)
    routes = torch.tensor([[[[2, 3], [3, 1]], [[-1, -1], [0, 0]], [[0, 3], [3, 0]]]], dtype=torch.int32)
    outputs = model(hidden, routed_experts=routes)
    for layer, (logits, scores, ids) in enumerate(outputs):
        expected_ids = routes[0, :, layer].long()
        expected_ids[1] = native[layer][2][1]
        torch.testing.assert_close(ids, expected_ids)
        expected = hidden.float()
        if normalize:
            expected = expected.gather(1, expected_ids).softmax(-1)
        else:
            expected = expected.softmax(-1).gather(1, expected_ids)
        torch.testing.assert_close(scores, expected.to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(logits, hidden)
    assert controller.resolve_count == 2
    torch.testing.assert_close(model(hidden), native, rtol=0, atol=0)
    assert not controller.is_active


@pytest.mark.parametrize("normalize", [False, True])
def test_qwen4_recompute_preserves_routes_and_gradients(normalize):
    model = _Gates(normalize)
    controller = _install(model)
    register_replay_context(controller.capture_replay_context)
    try:
        recompute_modules(model, RecomputePlanConfig(apply_modules=["layers.{*}"]))
        hidden = torch.tensor([[5.0, 2.0, 1.0, 0.0]], requires_grad=True)
        reference = hidden.detach().clone().requires_grad_()
        weights = [gate.weight.detach().clone().requires_grad_() for gate in model.layers]
        losses, expected = [], []
        for selection in ([[2, 3], [1, 2]], [[3, 1], [2, 0]]):
            routes = torch.tensor([[selection]])
            outputs = model(hidden, routed_experts=routes)
            for layer, (_, scores, ids) in enumerate(outputs):
                target = routes[0, :, layer]
                torch.testing.assert_close(ids, target)
                logits = reference @ weights[layer].T
                if normalize:
                    selected = logits.gather(-1, target).softmax(-1)
                else:
                    selected = logits.softmax(-1).gather(-1, target)
                losses.append(scores[0, 0])
                expected.append(selected[0, 0])
        controller.clear()
        sum(losses).backward()
        sum(expected).backward()
        assert controller.resolve_count == 8
        torch.testing.assert_close(hidden.grad, reference.grad)
        for gate, weight in zip(model.layers, weights):
            torch.testing.assert_close(gate.weight.grad, weight.grad)
    finally:
        unregister_replay_context(controller.capture_replay_context)
