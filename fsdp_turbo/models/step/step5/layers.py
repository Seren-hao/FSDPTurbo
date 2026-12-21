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

"""Step5 decoder block and dense/shared-expert MLP."""

from __future__ import annotations

import torch
from torch import nn

from .attention import Step5Attention
from .configuration import Step5Config
from .context_parallel import _ShardMetadata
from .experts import Step5MoE, step5_swiglu
from .normalization import Step5RMSNorm
from .runtime import _Step5AttentionMetadata


class Step5MLP(nn.Module):
    """Dense/shared-expert projections with pre-SiLU clipping."""

    def __init__(self, config: Step5Config, intermediate_size: int, limit: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.limit = limit

    def forward(self, hidden_states: torch.Tensor, *, contiguous_grads: bool = False) -> torch.Tensor:
        """Apply SwiGLU, optionally densifying gate/up gradients before projection backward."""
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        # CatBackward slices have twice the row stride expected by some NPU
        # matmul backward kernels, notably for 1280-token Ulysses shards.
        if contiguous_grads:
            for projection in (gate, up):
                if projection.requires_grad:
                    projection.register_hook(torch.Tensor.contiguous)
        gate_up = torch.cat((gate, up), dim=-1)
        activated = step5_swiglu(gate_up, self.limit)
        return self.down_proj(activated.to(hidden_states.dtype))


class Step5DecoderLayer(nn.Module):
    """Compose attention, normalization and dense/shared/routed expert branches."""

    def __init__(self, config: Step5Config, layer_idx: int, *, fused_experts: bool = False) -> None:
        super().__init__()
        self.self_attn = Step5Attention(config, layer_idx)
        self.input_layernorm = Step5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Step5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.fp32_residual = config.fp32_residual_connection
        if config.is_moe_layer(layer_idx):
            self.moe = Step5MoE(config, layer_idx, fused_experts=fused_experts)
            limit = config.swiglu_limits_shared[layer_idx] if config.swiglu_limits_shared else 7.0
            self.share_expert = Step5MLP(config, config.share_expert_dim, limit)
            self.mlp = None
        else:
            limit = config.swiglu_limits[layer_idx] if config.swiglu_limits else 7.0
            self.mlp = Step5MLP(config, config.intermediate_size, limit)
            self.moe = None
            self.share_expert = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_metadata: _Step5AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """Run a decoder layer with optional forward-local attention input facts."""
        residual = hidden_states.float() if self.fp32_residual else hidden_states
        attention_input = self.input_layernorm(hidden_states).to(self.self_attn.q_proj.weight.dtype)
        attention_output = self.self_attn(attention_input, position_ids, attention_mask, attention_metadata)
        hidden_states = residual + attention_output.float() if self.fp32_residual else residual + attention_output
        normalized = self.post_attention_layernorm(hidden_states)
        if self.moe is None:
            normalized = normalized.to(self.mlp.gate_proj.weight.dtype)
            feed_forward = self.mlp(normalized, contiguous_grads=isinstance(attention_metadata, _ShardMetadata))
        else:
            normalized = normalized.to(self.moe.gate.weight.dtype)
            feed_forward = self.moe(normalized).float() + self.share_expert(normalized).float()
            if not self.fp32_residual:
                feed_forward = feed_forward.to(hidden_states.dtype)
        hidden_states = hidden_states + feed_forward
        return hidden_states.float() if self.fp32_residual else hidden_states
