# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Step5 routing, expert storage and CPU/meta layout preparation."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu
from fsdp_turbo.ops.moe import swiglu

from .configuration import Step5Config


def step5_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply Step5's pre-activation clipping through the shared SwiGLU operators."""
    if limit > 0:
        return clipped_swiglu(gate_up, limit)
    return swiglu(gate_up, fused=gate_up.device.type == "npu" and gate_up.numel() > 0)


class _StackedExpertProjection(nn.Module):
    """Store one NK projection per expert."""

    def __init__(self, experts: int, output_size: int, input_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, output_size, input_size))


def _run_local_experts(
    hidden_states,
    indices,
    weights,
    gate_proj,
    up_proj,
    down_proj,
    limit,
):
    tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
    indices = indices.reshape(-1, indices.shape[-1])
    weights = weights.reshape_as(indices)
    output = torch.zeros_like(tokens, dtype=torch.float32)
    for expert_index in torch.unique(indices).tolist():
        token_indices, slots = torch.where(indices == expert_index)
        selected = tokens[token_indices]
        gate = F.linear(selected, gate_proj[expert_index])
        up = F.linear(selected, up_proj[expert_index])
        gate_up = torch.cat((gate, up), dim=-1)
        intermediate = step5_swiglu(gate_up, limit)
        contribution = F.linear(intermediate.to(tokens.dtype), down_proj[expert_index])
        contribution = contribution.float() * weights[token_indices, slots, None]
        output.index_add_(0, token_indices, contribution)
    return output.view_as(hidden_states)


class Step5Experts(nn.Module):
    """EP-owned NK experts with fused gate and up projections."""

    def __init__(
        self,
        gate_proj: nn.Parameter,
        up_proj: nn.Parameter | None,
        down_proj: nn.Parameter,
        limit: float,
    ) -> None:
        """Accept a fused gate tensor when ``up_proj`` is ``None``."""
        super().__init__()
        if up_proj is not None:
            if gate_proj.shape != up_proj.shape or gate_proj.ndim != 3 or down_proj.ndim != 3:
                raise ValueError("Step-5 experts require three stacked rank-3 projection tensors")
            if gate_proj.shape[0] != down_proj.shape[0]:
                raise ValueError("Step-5 expert projections disagree on the expert count")
            if gate_proj.device.type not in ("cpu", "meta"):
                raise ValueError("Fuse Step-5 expert weights before moving the model to NPU")
            if gate_proj.dtype != up_proj.dtype or gate_proj.requires_grad != up_proj.requires_grad:
                raise ValueError("Step-5 gate/up parameters must have matching dtype and grad state")
            gate_proj = nn.Parameter(
                torch.cat((gate_proj.detach(), up_proj.detach()), dim=1),
                requires_grad=gate_proj.requires_grad,
            )
        self.gate_up_proj = gate_proj
        self.num_experts, gate_up_size, self.hidden_dim = gate_proj.shape
        self.intermediate_size = gate_up_size // 2
        self.down_proj = down_proj
        self.limit = limit
        # TorchAO replaces the expert class while retaining instance fields.
        self.apply_expert_activation = partial(step5_swiglu, limit=limit)

    @classmethod
    def from_config(cls, config: Step5Config, limit: float) -> Step5Experts:
        """Allocate fused expert parameters directly on the current construction device."""
        experts, hidden, intermediate = config.moe_num_experts, config.hidden_size, config.moe_intermediate_size
        return cls(
            nn.Parameter(torch.empty(experts, 2 * intermediate, hidden)),
            None,
            nn.Parameter(torch.empty(experts, hidden, intermediate)),
            limit,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Run the fused NK expert bank without expert-parallel transport."""
        gate_proj, up_proj = self.gate_up_proj.split(self.intermediate_size, dim=1)
        return _run_local_experts(
            hidden_states,
            topk_indices,
            topk_weights,
            gate_proj,
            up_proj,
            self.down_proj,
            self.limit,
        )


class Step5MoE(nn.Module):
    """Sigmoid router and stacked routed-expert weights."""

    def __init__(self, config: Step5Config, layer_idx: int, *, fused_experts: bool = False) -> None:
        super().__init__()
        self.top_k = config.moe_top_k
        self.scaling_factor = config.moe_router_scaling_factor
        self.renormalize = config.norm_expert_weight
        self.limit = config.swiglu_limits[layer_idx] if config.swiglu_limits else 7.0
        self.gate = nn.Linear(config.hidden_size, config.moe_num_experts, bias=False)
        # Selection-only router bias is checkpoint state, not an optimized
        # parameter.  Keeping it as an FP32 buffer prevents it from mixing with
        # the BF16 gate in the enclosing FSDP2 parameter group.
        self.register_buffer(
            "router_bias",
            torch.zeros(config.moe_num_experts, dtype=torch.float32),
            persistent=True,
        )
        if fused_experts:
            self.experts = Step5Experts.from_config(config, self.limit)
            return
        self.gate_proj = _StackedExpertProjection(
            config.moe_num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
        )
        self.up_proj = _StackedExpertProjection(
            config.moe_num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
        )
        self.down_proj = _StackedExpertProjection(
            config.moe_num_experts,
            config.hidden_size,
            config.moe_intermediate_size,
        )

    def route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected expert weights and IDs for each input token."""
        logits = F.linear(hidden_states.float(), self.gate.weight.float())
        scores = torch.sigmoid(logits) + self.router_bias
        selected_scores, selected_experts = scores.topk(self.top_k, dim=-1)
        weights = selected_scores - self.router_bias[selected_experts]
        if self.renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return weights * self.scaling_factor, selected_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route tokens and adapt their shape to the shared expert interface."""
        weights, indices = self.route(hidden_states)
        if hasattr(self, "experts"):
            return self.experts(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                indices.reshape(-1, self.top_k),
                weights.reshape(-1, self.top_k),
            ).reshape_as(hidden_states)
        return _run_local_experts(
            hidden_states,
            indices,
            weights,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
            self.limit,
        )


def prepare_step5_model_for_fsdp(model: nn.Module) -> nn.Module:
    """Fuse Step5 gate/up on CPU or meta before quantization and parallelization."""
    found_moe = False
    for module in model.modules():
        if not isinstance(module, Step5MoE):
            continue
        found_moe = True
        if hasattr(module, "experts"):
            continue
        experts = Step5Experts(
            module.gate_proj.weight,
            module.up_proj.weight,
            module.down_proj.weight,
            module.limit,
        )
        del module.gate_proj
        del module.up_proj
        del module.down_proj
        module.experts = experts
    if not found_moe:
        raise RuntimeError("No Step5MoE modules were found in the model")
    _materialize_meta_buffers(model)
    model._step5_expert_layout_prepared = True
    return model


def _materialize_meta_buffers(model: nn.Module) -> None:
    # FSDP materializes parameter shards separately from these buffers.
    for item in model.modules():
        for name, buffer in item.named_buffers(recurse=False):
            if buffer.is_meta:
                item.register_buffer(
                    name,
                    torch.zeros_like(buffer, device="cpu"),
                    persistent=name not in item._non_persistent_buffers_set,
                )
