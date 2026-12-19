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
"""Unit tests for explicit MoE Rollout Routing Replay."""

import gc
import weakref

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.rl_accelerate.router_replay import (
    RouterReplayPlanConfig,
    resolve_router_replay,
    router_replay_modules,
)
from fsdp_turbo.fsdp_turbo_config import (
    CPPlanConfig,
    ChunkBatchPlanConfig,
    DistributedConfig,
    EPPlanConfig,
    FSDPTurboConfig,
    MemoryConfig,
    RLAccelerateConfig,
    _dict_to_dataclass,
    load_config_from_yaml,
)
from fsdp_turbo.memory.recompute.recompute import (
    RecomputePlanConfig,
    recompute_modules,
    register_replay_context,
    unregister_replay_context,
)


# ---------------------------------------------------------------------------
def _forward_to(module: nn.Module):
    def _forward(hidden_states: torch.Tensor):
        return module(hidden_states)

    return _forward


# Minimal synthetic MoE models representing the major router families
# ---------------------------------------------------------------------------


class _SimpleExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim, hidden_dim) * 0.1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x)
        for slot in range(idx.shape[-1]):
            expert_w = self.weight[idx[:, slot]]
            contrib = torch.bmm(x.unsqueeze(1), expert_w).squeeze(1)
            out = out + contrib * w[:, slot].unsqueeze(-1)
        return out.reshape(orig_shape)


class _SoftmaxTopKRouter(nn.Module):
    """Qwen3 / Qwen3.5 / Mixtral style: consumes both values and indices from torch.topk."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.2)

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        _, top_indices = torch.topk(probs, self.top_k, dim=-1)
        top_indices = resolve_router_replay(top_indices)
        top_values = probs.gather(-1, top_indices)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True)
        return logits, top_values.to(logits.dtype), top_indices


class _GroupedSigmoidRouter(nn.Module):
    """DeepSeek-V3 / GLM-5.3 / Kimi style: group topk + bias + unbiased scores.gather."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, num_group: int, topk_group: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_group = num_group
        self.topk_group = topk_group
        self.routed_scaling_factor = 2.0
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.2)
        self.register_buffer("e_score_correction_bias", torch.linspace(-0.5, 0.5, num_experts))

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat.float(), self.weight.float())
        scores = logits.sigmoid()
        choice = scores + self.e_score_correction_bias
        group_scores = choice.view(-1, self.num_group, self.num_experts // self.num_group).topk(2, dim=-1)[0].sum(-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
        allowed = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, self.num_experts // self.num_group)
            .reshape(-1, self.num_experts)
            .bool()
        )
        masked_choice = choice.masked_fill(~allowed, float("-inf"))
        top_indices = torch.topk(masked_choice, k=self.top_k, dim=-1, sorted=False)[1]
        top_indices = resolve_router_replay(top_indices)
        top_weights = scores.gather(1, top_indices)
        top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, top_weights * self.routed_scaling_factor, top_indices


class _BareLinearGateMoE(nn.Module):
    """Step5 / Qwen2-MoE style: gate is nn.Linear, topk runs on 3D [B, S, E] in parent MoE."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.register_buffer("router_bias", torch.linspace(-0.3, 0.3, num_experts))
        self.experts = _SimpleExperts(num_experts, hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states.float(), self.gate.weight.float())
        scores = torch.sigmoid(logits)
        indices = (scores + self.router_bias).topk(self.top_k, dim=-1).indices
        indices = resolve_router_replay(indices)
        weights = scores.gather(-1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return self.experts(hidden_states, indices, weights.to(hidden_states.dtype))


class _MoEBlock(nn.Module):
    def __init__(self, router: nn.Module, num_experts: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = router
        self.experts = _SimpleExperts(num_experts, hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        _, weights, indices = self.gate(hidden_states)
        return self.experts(hidden_states, indices, weights)


class _DecoderLayer(nn.Module):
    def __init__(self, mlp: nn.Module, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mlp = mlp

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.mlp(self.proj(hidden_states))


class _ToyMoEModel(nn.Module):
    """Strict-signature model that does NOT accept routed_experts."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        hidden_dim: int = 16,
        num_layers: int = 3,
        num_dense_layers: int = 0,
        router_kind: str = "softmax",
        num_experts: int = 8,
        top_k: int = 2,
        with_mtp: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        layers = []
        for idx in range(num_layers):
            if idx < num_dense_layers:
                mlp: nn.Module = nn.Linear(hidden_dim, hidden_dim, bias=False)
            elif router_kind == "softmax":
                mlp = _MoEBlock(_SoftmaxTopKRouter(hidden_dim, num_experts, top_k), num_experts, hidden_dim)
            elif router_kind == "grouped_sigmoid":
                mlp = _MoEBlock(
                    _GroupedSigmoidRouter(hidden_dim, num_experts, top_k, num_group=2, topk_group=1),
                    num_experts,
                    hidden_dim,
                )
            elif router_kind == "bare_linear":
                mlp = _BareLinearGateMoE(hidden_dim, num_experts, top_k)
            else:
                raise ValueError(router_kind)
            layers.append(_DecoderLayer(mlp, hidden_dim))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        if with_mtp:
            self.mtp = nn.Module()
            self.mtp.layers = nn.ModuleList(
                [
                    _DecoderLayer(
                        _MoEBlock(_SoftmaxTopKRouter(hidden_dim, num_experts, top_k), num_experts, hidden_dim),
                        hidden_dim,
                    )
                ]
            )
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.use_checkpoint: str | None = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for layer in self.model.layers:
            if self.use_checkpoint == "non_reentrant":
                hidden = checkpoint(layer, hidden, use_reentrant=False)
            elif self.use_checkpoint == "reentrant":
                hidden = checkpoint(layer, hidden, use_reentrant=True)
            else:
                hidden = layer(hidden)
        return self.lm_head(hidden)


def _apply_modules_for_toy(num_dense_layers: int, num_layers: int, router_kind: str) -> list[str]:
    suffix = "mlp" if router_kind == "bare_linear" else "mlp.gate"
    return [f"model.layers.{{{num_dense_layers}-{num_layers - 1}}}.{suffix}"]


# ---------------------------------------------------------------------------
# Core replay correctness across router families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router_kind", ["softmax", "grouped_sigmoid", "bare_linear"])
def test_rollout_routing_replay_honors_fallbacks_and_preserves_gradients(router_kind: str) -> None:
    torch.manual_seed(11)
    model = _ToyMoEModel(num_layers=4, num_dense_layers=1, router_kind=router_kind, num_experts=8, top_k=2)
    ids = torch.randint(0, 32, (2, 5))

    native_out = model(input_ids=ids).detach()

    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=_apply_modules_for_toy(1, 4, router_kind),
        num_experts=8,
    )
    controller = router_replay_modules(model, plan)
    assert controller is not None
    assert controller.num_moe_layers == 3
    assert controller.total_decoder_layers == 4
    assert getattr(model, "supports_rollout_router_replay") is True

    # Omitting routed_experts runs native routing without modifying model signature.
    torch.testing.assert_close(model(input_ids=ids), native_out, atol=0, rtol=0)

    # All -1 sentinel and all-zero unrecorded rows (top_k > 1) both fall back to native routing.
    all_minus_one = torch.full((2, 5, 4, 2), -1, dtype=torch.int16)
    torch.testing.assert_close(model(input_ids=ids, routed_experts=all_minus_one), native_out, atol=0, rtol=0)

    all_zero = torch.zeros((2, 5, 4, 2), dtype=torch.int16)
    torch.testing.assert_close(model(input_ids=ids, routed_experts=all_zero), native_out, atol=0, rtol=0)

    # Mix explicit routes, middle all-zero (multi-turn tool tokens), and trailing -1 pad.
    mixed = torch.zeros((2, 5, 4, 2), dtype=torch.int16)
    mixed[:, 0:2, 1] = torch.tensor([6, 7], dtype=torch.int16)
    mixed[:, 3, 1] = torch.tensor([2, 4], dtype=torch.int16)
    mixed[:, 4, :] = -1
    mixed[:, :4, 2] = torch.tensor([1, 5], dtype=torch.int16)
    mixed[:, :4, 3] = torch.tensor([0, 4], dtype=torch.int16)
    out = model(input_ids=ids, routed_experts=mixed)
    assert not torch.allclose(out, native_out)
    out.sum().backward()

    for layer_idx in (1, 2, 3):
        gate = model.model.layers[layer_idx].mlp.gate
        assert gate.weight.grad is not None
        assert gate.weight.grad.abs().sum() > 0
        experts = model.model.layers[layer_idx].mlp.experts
        assert experts.weight.grad is not None
        assert experts.weight.grad.abs().sum() > 0


def test_explicit_apply_modules_selects_backbone_only_and_rejects_empty_or_unmatched() -> None:
    torch.manual_seed(17)
    model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2, with_mtp=True)

    with pytest.raises(ValueError, match="apply_modules must be non-empty"):
        router_replay_modules(model, RouterReplayPlanConfig(mode="rollout_routing_replay", num_experts=6))

    with pytest.raises(ValueError, match="num_experts must be a positive integer"):
        router_replay_modules(
            model,
            RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["model.layers.{1-2}.mlp.gate"]),
        )

    with pytest.raises(RuntimeError, match="matched no modules"):
        router_replay_modules(
            model,
            RouterReplayPlanConfig(
                mode="rollout_routing_replay",
                apply_modules=["model.layers.{*}.nonexistent"],
                num_experts=6,
            ),
        )

    controller = router_replay_modules(
        model,
        RouterReplayPlanConfig(
            mode="rollout_routing_replay",
            apply_modules=["model.layers.{1-2}.mlp.gate"],
            num_experts=6,
        ),
    )
    assert controller is not None
    assert controller.num_moe_layers == 2
    assert controller.total_decoder_layers == 3
    assert [t.layer_idx for t in controller.targets] == [1, 2]
    assert all("mtp" not in t.fqn for t in controller.targets)


def test_softmax_router_gradients_match_explicit_gather_reference() -> None:
    """Verify explicit resolve_router_replay + gather preserves exact router gradients."""
    torch.manual_seed(23)
    router = _SoftmaxTopKRouter(hidden_dim=8, num_experts=6, top_k=2)
    x = torch.randn(2, 4, 8, requires_grad=True)
    forced = torch.tensor([[[4, 1], [5, 0], [2, 3], [0, 5]], [[3, 2], [1, 4], [5, 2], [4, 0]]], dtype=torch.int64)

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = router.weight.detach().clone().requires_grad_(True)
    probs = F.softmax(F.linear(x_ref.reshape(-1, 8), w_ref).float(), dim=-1)
    vals_ref = probs.gather(-1, forced.reshape(-1, 2))
    vals_ref = (vals_ref / vals_ref.sum(dim=-1, keepdim=True)).to(x_ref.dtype)
    loss_ref = (vals_ref * torch.linspace(0.5, 1.5, vals_ref.numel()).view_as(vals_ref)).sum()
    loss_ref.backward()

    wrapper = nn.Module()
    wrapper.gate = router
    wrapper.experts = _SimpleExperts(6, 8)
    wrapper.forward = _forward_to(wrapper.gate)
    controller = router_replay_modules(
        wrapper,
        RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["gate"], num_experts=6),
    )
    assert controller is not None

    _, vals, idx = wrapper(x, routed_experts=forced.unsqueeze(2))
    torch.testing.assert_close(idx, forced.reshape(-1, 2))
    torch.testing.assert_close(vals, vals_ref)
    loss = (vals * torch.linspace(0.5, 1.5, vals.numel()).view_as(vals)).sum()
    loss.backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(router.weight.grad, w_ref.grad)


def test_compact_moe_only_layer_slots_and_rejects_non_4d_routes() -> None:
    torch.manual_seed(31)
    model = _ToyMoEModel(num_layers=4, num_dense_layers=2, router_kind="grouped_sigmoid", num_experts=8, top_k=2)
    # Intentionally specify apply_modules in reverse layer order to verify moe_idx follows layer_idx ascending.
    controller = router_replay_modules(
        model,
        RouterReplayPlanConfig(
            mode="rollout_routing_replay",
            apply_modules=["model.layers.3.mlp.gate", "model.layers.2.mlp.gate"],
            num_experts=8,
        ),
    )
    assert controller is not None
    assert [(t.layer_idx, t.moe_idx) for t in controller.targets] == [(2, 0), (3, 1)]

    ids = torch.randint(0, 32, (2, 3))
    abs_routes = torch.full((2, 3, 4, 2), -1, dtype=torch.int32)
    abs_routes[:, :, 2] = torch.tensor([5, 6], dtype=torch.int32)
    abs_routes[:, :, 3] = torch.tensor([1, 7], dtype=torch.int32)

    compact_routes = abs_routes[:, :, 2:, :]
    out_abs = model(input_ids=ids, routed_experts=abs_routes)
    out_compact = model(input_ids=ids, routed_experts=compact_routes)
    torch.testing.assert_close(out_compact, out_abs, atol=0, rtol=0)

    with pytest.raises(ValueError, match="must be 4D"):
        model(input_ids=ids, routed_experts=compact_routes.reshape(6, 2, 2))


# ---------------------------------------------------------------------------
# Activation checkpointing / recomputation & metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ckpt_mode", ["non_reentrant", "reentrant", "fsdp_turbo_recompute"])
def test_survives_activation_checkpointing_with_exact_gradients(ckpt_mode: str) -> None:
    torch.manual_seed(42)
    ref_model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2)
    ckpt_model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2)
    ckpt_model.load_state_dict(ref_model.state_dict())

    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=_apply_modules_for_toy(1, 3, "softmax"),
        num_experts=6,
    )
    router_replay_modules(ref_model, plan)
    ckpt_ctrl = router_replay_modules(ckpt_model, plan)
    assert ckpt_ctrl is not None

    if ckpt_mode == "fsdp_turbo_recompute":
        recompute_modules(ckpt_model, RecomputePlanConfig(apply_modules=["model.layers.{*}"]))
    else:
        ckpt_model.use_checkpoint = ckpt_mode

    ids = torch.randint(0, 32, (2, 4))
    routes = torch.zeros((2, 4, 3, 2), dtype=torch.int32)
    routes[:, :3, 1] = torch.tensor([4, 5], dtype=torch.int32)
    routes[:, :3, 2] = torch.tensor([0, 3], dtype=torch.int32)

    out_ref = ref_model(input_ids=ids, routed_experts=routes)
    out_ref.sum().backward()

    out_ckpt = ckpt_model(input_ids=ids, routed_experts=routes)
    out_ckpt.sum().backward()

    torch.testing.assert_close(out_ckpt, out_ref)
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), ckpt_model.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, msg=f"grad mismatch on {n1}")


# ---------------------------------------------------------------------------
# Fail-fast protection & explicit resolve_router_replay seam
# ---------------------------------------------------------------------------


def test_active_replay_fails_fast_when_router_misses_resolve_and_on_token_mismatch() -> None:
    torch.manual_seed(5)

    class _UnhookedFusedMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = 4
            self.gate = nn.Linear(8, 4, bias=False)
            self.experts = _SimpleExperts(4, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scores = F.softmax(self.gate(x), dim=-1)
            indices = scores.argsort(dim=-1, descending=True)[..., :2]
            weights = scores.gather(-1, indices)
            return self.experts(x, indices, weights)

    model = nn.Module()
    model.layers = nn.ModuleList([_UnhookedFusedMoE()])
    model.forward = _forward_to(model.layers[0])
    router_replay_modules(
        model,
        RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["layers.{*}"], num_experts=4),
    )

    x = torch.randn(2, 3, 8)
    forced = torch.zeros((2, 3, 1, 2), dtype=torch.int32)
    with pytest.raises(RuntimeError, match=r"resolve_router_replay\(\) was not called"):
        model(x, routed_experts=forced)

    # Token count mismatch also fails fast instead of silently skipping replay.
    toy = _ToyMoEModel(num_layers=2, num_dense_layers=1, num_experts=4, top_k=2)
    router_replay_modules(
        toy,
        RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["model.layers.1.mlp.gate"], num_experts=4),
    )
    with pytest.raises(ValueError, match="token count .* does not match"):
        toy(input_ids=torch.randint(0, 32, (2, 4)), routed_experts=torch.zeros((2, 3, 2, 2), dtype=torch.int32))


def test_resolve_router_replay_infers_layer_idx_and_leaves_auxiliary_topk_untouched() -> None:
    torch.manual_seed(7)

    class _CustomMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = 4
            self.gate = nn.Linear(8, 4, bias=False)
            self.experts = _SimpleExperts(4, 8)
            self.last_aux_idx: torch.Tensor | None = None
            self.last_selected: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scores = F.softmax(self.gate(x), dim=-1)
            # Auxiliary same-shape torch.topk is never implicitly intercepted.
            _, self.last_aux_idx = torch.topk(scores, 2, dim=-1)
            native_idx = scores.argsort(dim=-1, descending=True)[..., :2]
            # Omitting layer_idx automatically uses the active wrapped target's static layer_idx.
            selected = resolve_router_replay(native_idx)
            self.last_selected = selected
            weights = scores.gather(-1, selected)
            return self.experts(x, selected, weights)

    model = nn.Module()
    model.layers = nn.ModuleList([_CustomMoE(), _CustomMoE()])
    model.forward = lambda hidden_states: model.layers[1](model.layers[0](hidden_states))

    x = torch.randn(2, 3, 8)
    native = model(x)
    native_aux0 = model.layers[0].last_aux_idx.clone()

    controller = router_replay_modules(
        model,
        RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["layers.{*}"], num_experts=4),
    )
    assert controller is not None
    forced = torch.tensor([[2, 3], [0, 1]], dtype=torch.int32).view(1, 1, 2, 2).expand(2, 3, 2, 2).contiguous()
    replayed = model(x, routed_experts=forced)
    assert not torch.allclose(replayed, native)
    torch.testing.assert_close(model.layers[0].last_aux_idx, native_aux0)
    torch.testing.assert_close(model.layers[0].last_selected, forced[:, :, 0, :].long())
    torch.testing.assert_close(model.layers[1].last_selected, forced[:, :, 1, :].long())

    # Explicit layer_idx + controller also works outside a wrapped module forward.
    explicit = resolve_router_replay(torch.zeros((2, 3, 2), dtype=torch.long), layer_idx=1, controller=controller)
    torch.testing.assert_close(explicit, forced[:, :, 1, :].long())


def test_explicit_num_experts_and_nested_modulelist_layer_idx() -> None:
    class _NestedMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Transposed custom router weight [H, E] cannot confuse explicit num_experts.
            self.weight = nn.Parameter(torch.randn(8, 8) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(x @ self.weight, dim=-1)
            _, native_idx = torch.topk(probs, 2, dim=-1)
            selected = resolve_router_replay(native_idx)
            return probs.gather(-1, selected)

    outer = nn.Module()
    stage = nn.Module()
    # Non-standard ModuleList name ("decoder_blocks") proves zero-regex ModuleList discovery.
    stage.decoder_blocks = nn.ModuleList([nn.Identity(), _NestedMoE()])
    outer.stages = nn.ModuleList([stage])
    outer.forward = _forward_to(outer.stages[0].decoder_blocks[1])

    controller = router_replay_modules(
        outer,
        RouterReplayPlanConfig(
            mode="rollout_routing_replay", apply_modules=["stages.0.decoder_blocks.1"], num_experts=8
        ),
    )
    assert controller is not None
    assert controller.total_decoder_layers == 2
    assert controller.targets[0].layer_idx == 1
    assert controller.targets[0].num_experts == 8

    x = torch.randn(1, 3, 8)
    forced = torch.zeros((1, 3, 2, 2), dtype=torch.int32)
    forced[:, :, 1] = torch.tensor([6, 7], dtype=torch.int32)
    out = outer(x, routed_experts=forced)
    assert out.shape == (1, 3, 2)


# ---------------------------------------------------------------------------
# Validation, CP post-embed sharding, and FSDPTurboConfig validation
# ---------------------------------------------------------------------------


def test_validation_rejects_invalid_routes_and_configs(tmp_path) -> None:
    torch.manual_seed(9)
    model = _ToyMoEModel(num_layers=2, num_dense_layers=1, num_experts=4, top_k=2)
    router_replay_modules(
        model,
        RouterReplayPlanConfig(
            mode="rollout_routing_replay",
            apply_modules=["model.layers.1.mlp.gate"],
            num_experts=4,
        ),
    )
    ids = torch.randint(0, 32, (1, 3))

    with pytest.raises(TypeError, match="integer dtype"):
        model(input_ids=ids, routed_experts=torch.zeros((1, 3, 2, 2), dtype=torch.float32))

    with pytest.raises(ValueError, match="layer slots"):
        model(input_ids=ids, routed_experts=torch.zeros((1, 3, 5, 2), dtype=torch.int32))

    # FSDPTurboConfig validation, dict deserialization, and YAML loading.
    cfg = _dict_to_dataclass(
        FSDPTurboConfig,
        {
            "rl_accelerate": {
                "router_replay_plan": {
                    "mode": "rollout_routing_replay",
                    "apply_modules": ["model.layers.{*}.mlp.gate"],
                    "num_experts": 64,
                }
            }
        },
    )
    assert cfg.rl_accelerate.router_replay_plan.mode == "rollout_routing_replay"
    assert cfg.rl_accelerate.router_replay_plan.enabled is True
    assert cfg.rl_accelerate.router_replay_plan.apply_modules == ["model.layers.{*}.mlp.gate"]
    assert cfg.rl_accelerate.router_replay_plan.num_experts == 64

    yaml_path = tmp_path / "rl_accelerate_router_replay.yaml"
    yaml_path.write_text(
        "rl_accelerate:\n"
        "  router_replay_plan:\n"
        "    mode: rollout_routing_replay\n"
        "    apply_modules:\n"
        '      - "model.layers.{*}.mlp.gate"\n'
        "    num_experts: 64\n",
        encoding="utf-8",
    )
    yaml_cfg = load_config_from_yaml(yaml_path)
    assert yaml_cfg.rl_accelerate.router_replay_plan.enabled is True
    assert yaml_cfg.rl_accelerate.router_replay_plan.num_experts == 64

    with pytest.raises(ValueError, match="apply_modules must be non-empty"):
        FSDPTurboConfig(
            rl_accelerate=RLAccelerateConfig(
                router_replay_plan=RouterReplayPlanConfig(mode="rollout_routing_replay", num_experts=64)
            )
        )

    with pytest.raises(ValueError, match="num_experts must be a positive integer"):
        FSDPTurboConfig(
            rl_accelerate=RLAccelerateConfig(
                router_replay_plan=RouterReplayPlanConfig(
                    mode="rollout_routing_replay",
                    apply_modules=["model.layers.{*}.mlp.gate"],
                )
            )
        )

    with pytest.raises(ValueError, match="Unsupported rl_accelerate.router_replay_plan.mode"):
        FSDPTurboConfig(
            rl_accelerate=RLAccelerateConfig(
                router_replay_plan=RouterReplayPlanConfig(
                    mode="R3",
                    apply_modules=["model.layers.{*}.mlp.gate"],
                    num_experts=64,
                )
            )
        )

    with pytest.raises(ValueError, match="fixed_router"):
        FSDPTurboConfig(
            distributed=DistributedConfig(ep_plan=EPPlanConfig(fixed_router=True)),
            rl_accelerate=RLAccelerateConfig(
                router_replay_plan=RouterReplayPlanConfig(
                    mode="rollout_routing_replay",
                    apply_modules=["model.layers.{*}.mlp.gate"],
                    num_experts=64,
                )
            ),
        )

    with pytest.raises(ValueError, match="chunk_batch"):
        FSDPTurboConfig(
            rl_accelerate=RLAccelerateConfig(
                router_replay_plan=RouterReplayPlanConfig(
                    mode="rollout_routing_replay",
                    apply_modules=["model.layers.{*}.mlp.gate"],
                    num_experts=64,
                )
            ),
            memory=MemoryConfig(
                chunk_batch=True,
                chunk_batch_plan=ChunkBatchPlanConfig(chunk_mbs=1, apply_modules=["model.layers.{*}"]),
            ),
        )

    kv_native_cfg = FSDPTurboConfig(
        distributed=DistributedConfig(
            kv_allgather_parallel_size=2,
            cp_plan=CPPlanConfig(kv_allgather_native=True),
        ),
        rl_accelerate=RLAccelerateConfig(
            router_replay_plan=RouterReplayPlanConfig(
                mode="rollout_routing_replay",
                apply_modules=["model.layers.{*}.mlp.gate"],
                num_experts=64,
            )
        ),
    )
    assert kv_native_cfg.rl_accelerate.router_replay_plan.enabled is True


def test_controller_handles_post_embedding_cp_slicing_contiguous_and_zigzag() -> None:
    """When a VLM slices hidden_states after embedding, the controller slices global routes per rank."""
    torch.manual_seed(55)
    cp_size = 2

    class _PostEmbedCPModel(nn.Module):
        def __init__(self, cp_rank: int, zigzag: bool = False) -> None:
            super().__init__()
            self.cp_rank = cp_rank
            self.zigzag = zigzag
            self.embed = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_DecoderLayer(_MoEBlock(_SoftmaxTopKRouter(8, 4, 2), 4, 8), 8)])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            hidden = self.embed(input_ids)
            if not self.zigzag:
                half = hidden.shape[1] // cp_size
                local = hidden[:, self.cp_rank * half : (self.cp_rank + 1) * half]
            else:
                blocks = hidden.chunk(2 * cp_size, dim=1)
                local = torch.cat((blocks[self.cp_rank], blocks[2 * cp_size - 1 - self.cp_rank]), dim=1)
            return self.layers[0](local)

    ids = torch.randint(0, 32, (2, 8))
    # Distinct routes across batch=2 samples ensure CP slices along seq dim (dim=1) per sample.
    sample0 = torch.tensor(
        [[[0, 1]], [[1, 2]], [[2, 3]], [[3, 0]], [[1, 3]], [[2, 0]], [[0, 2]], [[3, 1]]],
        dtype=torch.int32,
    )
    sample1 = torch.tensor(
        [[[3, 2]], [[2, 1]], [[1, 0]], [[0, 3]], [[3, 1]], [[0, 2]], [[2, 0]], [[1, 3]]],
        dtype=torch.int32,
    )
    global_routes = torch.stack((sample0, sample1), dim=0)

    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=["layers.{*}.mlp.gate"],
        num_experts=4,
    )
    for zigzag in (False, True):
        m0 = _PostEmbedCPModel(cp_rank=0, zigzag=zigzag)
        m1 = _PostEmbedCPModel(cp_rank=1, zigzag=zigzag)
        m1.load_state_dict(m0.state_dict())
        router_replay_modules(m0, plan, cp_rank=0, cp_size=cp_size, zigzag=zigzag)
        router_replay_modules(m1, plan, cp_rank=1, cp_size=cp_size, zigzag=zigzag)

        out0 = m0(ids, routed_experts=global_routes)
        out1 = m1(ids, routed_experts=global_routes)

        if not zigzag:
            r0, r1 = global_routes[:, :4], global_routes[:, 4:]
        else:
            b = global_routes.chunk(4, dim=1)
            r0 = torch.cat((b[0], b[3]), dim=1)
            r1 = torch.cat((b[1], b[2]), dim=1)
        torch.testing.assert_close(out0, m0(ids, routed_experts=r0))
        torch.testing.assert_close(out1, m1(ids, routed_experts=r1))


def test_multiple_forwards_before_backward_preserve_per_forward_routes_under_recompute() -> None:
    """Multiple forwards before a combined backward must replay each forward's own frozen snapshot."""
    torch.manual_seed(77)
    ref_model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2)
    ckpt_model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2)
    ckpt_model.load_state_dict(ref_model.state_dict())

    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=_apply_modules_for_toy(1, 3, "softmax"),
        num_experts=6,
    )
    router_replay_modules(ref_model, plan)
    ckpt_ctrl = router_replay_modules(ckpt_model, plan)
    assert ckpt_ctrl is not None

    register_replay_context(ckpt_ctrl.capture_replay_context)
    recompute_modules(ckpt_model, RecomputePlanConfig(apply_modules=["model.layers.{*}"]))

    try:
        ids1 = torch.randint(0, 32, (2, 4))
        ids2 = torch.randint(0, 32, (2, 4))
        routes1 = torch.zeros((2, 4, 3, 2), dtype=torch.int32)
        routes1[:, :3, 1] = torch.tensor([4, 5], dtype=torch.int32)
        routes1[:, :3, 2] = torch.tensor([0, 3], dtype=torch.int32)

        routes2 = torch.zeros((2, 4, 3, 2), dtype=torch.int32)
        routes2[:, :3, 1] = torch.tensor([1, 2], dtype=torch.int32)
        routes2[:, :3, 2] = torch.tensor([4, 5], dtype=torch.int32)

        # Case A: two distinct replayed forwards followed by controller.clear() and combined backward.
        ref_out1 = ref_model(input_ids=ids1, routed_experts=routes1)
        ref_out2 = ref_model(input_ids=ids2, routed_experts=routes2)
        (ref_out1.sum() + ref_out2.sum()).backward()

        routes1_buf = routes1.clone()
        ckpt_out1 = ckpt_model(input_ids=ids1, routed_experts=routes1_buf)
        routes1_buf.fill_(0)
        ckpt_out2 = ckpt_model(input_ids=ids2, routed_experts=routes2)
        ckpt_ctrl.clear()
        (ckpt_out1.sum() + ckpt_out2.sum()).backward()

        torch.testing.assert_close(ckpt_out1, ref_out1)
        torch.testing.assert_close(ckpt_out2, ref_out2)
        for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), ckpt_model.named_parameters()):
            assert n1 == n2
            torch.testing.assert_close(p2.grad, p1.grad, msg=f"grad mismatch on {n1} (two replayed forwards)")

        # Case B: one replayed forward followed by a native forward (no routed_experts), then combined backward.
        ref_model.zero_grad(set_to_none=True)
        ckpt_model.zero_grad(set_to_none=True)

        ref_rep = ref_model(input_ids=ids1, routed_experts=routes1)
        ref_nat = ref_model(input_ids=ids2)
        (ref_rep.sum() + ref_nat.sum()).backward()

        ckpt_rep = ckpt_model(input_ids=ids1, routed_experts=routes1)
        ckpt_nat = ckpt_model(input_ids=ids2)
        (ckpt_rep.sum() + ckpt_nat.sum()).backward()

        torch.testing.assert_close(ckpt_rep, ref_rep)
        torch.testing.assert_close(ckpt_nat, ref_nat)
        for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), ckpt_model.named_parameters()):
            assert n1 == n2
            torch.testing.assert_close(p2.grad, p1.grad, msg=f"grad mismatch on {n1} (replayed + native forward)")
    finally:
        unregister_replay_context(ckpt_ctrl.capture_replay_context)


def test_reinstalling_router_replay_modules_raises_runtime_error() -> None:
    model = _ToyMoEModel(num_layers=3, num_dense_layers=1, router_kind="softmax", num_experts=6, top_k=2)
    assert router_replay_modules(model, RouterReplayPlanConfig(mode="disabled")) is None

    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=["model.layers.{1-2}.mlp.gate"],
        num_experts=6,
    )
    assert router_replay_modules(model, plan) is not None
    with pytest.raises(RuntimeError, match="already installed"):
        router_replay_modules(model, plan)


def test_multi_controller_method_level_recompute_isolation() -> None:
    """Two controllers entering module=None replay contexts must stay isolated."""
    torch.manual_seed(91)
    m_a = _ToyMoEModel(num_layers=2, num_dense_layers=0, router_kind="softmax", num_experts=4, top_k=2)
    m_b = _ToyMoEModel(num_layers=2, num_dense_layers=0, router_kind="softmax", num_experts=4, top_k=2)
    plan = RouterReplayPlanConfig(
        mode="rollout_routing_replay",
        apply_modules=["model.layers.{*}.mlp.gate"],
        num_experts=4,
    )
    ctrl_a = router_replay_modules(m_a, plan)
    ctrl_b = router_replay_modules(m_b, plan)
    assert ctrl_a is not None and ctrl_b is not None

    routes_a = torch.tensor([[2, 3], [0, 3]], dtype=torch.int32).view(1, 1, 2, 2).expand(1, 4, 2, 2).contiguous()
    routes_b = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32).view(1, 1, 2, 2).expand(1, 4, 2, 2).contiguous()
    ctrl_a.set_routed_experts(routes_a)
    ctrl_b.set_routed_experts(routes_b)

    # Simulate method-level recompute passing module=None to both controllers sequentially.
    ctx_a = ctrl_a.capture_replay_context(None)
    ctx_b = ctrl_b.capture_replay_context(None)
    ctrl_a.clear()
    ctrl_b.clear()

    with ctx_a, ctx_b:
        assert ctrl_a.is_active is True
        assert ctrl_b.is_active is True
        native = torch.zeros((4, 2), dtype=torch.long)
        res_a = ctrl_a.resolve_by_layer_index(native, 0)
        res_b = ctrl_b.resolve_by_layer_index(native, 0)
        torch.testing.assert_close(res_a, routes_a[0, :, 0, :].long())
        torch.testing.assert_close(res_b, routes_b[0, :, 0, :].long())

    with pytest.raises(ValueError, match="not registered"):
        with ctx_a:
            ctrl_a.resolve_by_layer_index(torch.zeros((4, 2), dtype=torch.long), -1)
    with pytest.raises(ValueError, match="not registered"):
        with ctx_a:
            ctrl_a.resolve_by_layer_index(torch.zeros((4, 2), dtype=torch.long), 5)


def test_fsdp_turbo_weakref_recompute_registration() -> None:
    """Dropping FSDPTurbo + model allows controller GC and cleans up recompute registry via weakref."""
    from types import SimpleNamespace

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.memory.recompute import recompute as recompute_mod

    before_count = len(recompute_mod._replay_context_fns)

    class _StubFSDPTurbo(FSDPTurbo):
        def __init__(self, model: nn.Module, config: FSDPTurboConfig) -> None:
            super(FSDPTurbo, self).__init__()
            self.model = model
            self.config = config
            self.parallel_state = SimpleNamespace(get_cp_group_size=lambda: 1, get_cp_rank=lambda: 0)
            self.router_replay_controller = None

    model = _ToyMoEModel(num_layers=2, num_dense_layers=0, router_kind="softmax", num_experts=4, top_k=2)
    config = FSDPTurboConfig(
        rl_accelerate=RLAccelerateConfig(
            router_replay_plan=RouterReplayPlanConfig(
                mode="rollout_routing_replay",
                apply_modules=["model.layers.{*}.mlp.gate"],
                num_experts=4,
            )
        )
    )
    turbo = _StubFSDPTurbo(model, config)
    turbo.apply_router_replay_modules()
    ctrl_ref = weakref.ref(turbo.router_replay_controller)
    assert len(recompute_mod._replay_context_fns) == before_count + 1
    del model, turbo
    gc.collect()
    assert ctrl_ref() is None
    assert len(recompute_mod._replay_context_fns) == before_count


def test_find_layer_slot_handles_nested_router_module_list_and_explicit_layer_idx():
    from fsdp_turbo.rl_accelerate.router_replay.router_replay import _find_layer_slot, _resolve_router_targets

    class _LayerWithRouterList(nn.Module):
        def __init__(self, explicit_idx=None):
            super().__init__()
            if explicit_idx is not None:
                self.layer_idx = explicit_idx
            self.mlp = nn.Module()
            self.mlp.routers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    # Case 1: layers[3] has explicit layer_idx=3 while routers[0] has none -> skips routers[0], resolves to 3.
    model_explicit = nn.Module()
    model_explicit.layers = nn.ModuleList([_LayerWithRouterList(explicit_idx=i) for i in range(5)])
    assert _find_layer_slot(model_explicit, "layers.3.mlp.routers.0") == (3, 5)

    # Case 2: Neither layers[i] nor routers[0] has layer_idx across multiple layers ->
    # _resolve_targets detects collision on routers.0 and steps outward to layers.{*}.
    model_plain = nn.Module()
    model_plain.layers = nn.ModuleList([_LayerWithRouterList() for _ in range(5)])
    targets, total_layers = _resolve_router_targets(model_plain, ["layers.{*}.mlp.routers.0"], num_experts=4)
    assert [t.layer_idx for t, _ in targets] == [0, 1, 2, 3, 4]
    assert total_layers == 5

    # Case 3: Multi-stage container where inner layers[2] declares explicit layer_idx=10.
    stage = nn.Module()
    stage.layers = nn.ModuleList([_LayerWithRouterList(explicit_idx=8 + i) for i in range(4)])
    model_staged = nn.Module()
    model_staged.stages = nn.ModuleList([stage])
    assert _find_layer_slot(model_staged, "stages.0.layers.2.mlp.routers.0") == (10, 4)
