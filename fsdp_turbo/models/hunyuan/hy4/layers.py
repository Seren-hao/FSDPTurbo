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

"""Optional Hy4 decoder kernels preserving the released parameter layout."""

import torch
from torch.nn import functional as F
from transformers.models.hy_v4_vl import modeling_hy_v4_vl as hf

from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu
from fsdp_turbo.ops.ihc_post import ihc_post
from fsdp_turbo.ops.ihc_pre import ihc_pre
from fsdp_turbo.ops.moe import swiglu
from fsdp_turbo.ops.moe_gating_topk import moe_gating_topk
from fsdp_turbo.ops.rms_norm import rms_norm


class Hy4Experts(hf.HYV4VLExperts):
    """Preserve asymmetric clipping when EP replaces the native expert loop."""

    def __init__(self, config):
        super().__init__(config)
        self.fused = getattr(config, "use_fused_clipped_swiglu", False)

    def _apply_gate(self, gate_up):
        if self.fused:
            return clipped_swiglu(gate_up, self.swiglu_limit)
        return super()._apply_gate(gate_up)

    def apply_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Apply the same gate for grouped GEMMs and native experts."""
        return self._apply_gate(gate_up)


class Hy4MLP(hf.HYV4VLMLP):
    """Use fused SwiGLU without introducing duplicate gate/up parameters."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine the two projections only for activation."""
        return self.down_proj(swiglu(torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)))


class Hy4Router(hf.HYV4VLTopkRouter):
    """Select experts with the released grouped sigmoid router."""

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the native logits, normalized weights and expert indices."""
        if not self.norm_topk_prob:
            return super().forward(hidden_states)
        logits = F.linear(hidden_states.flatten(0, -2).float(), self.weight.float())
        weights, indices = moe_gating_topk(
            logits,
            self.e_score_correction_bias.float(),
            self.top_k,
            self.topk_group,
            self.num_group,
            self.routed_scaling_factor,
        )
        return logits, weights, indices


class Hy4RMSNorm(hf.HYV4VLRMSNorm):
    """Use the configured RMSNorm backend."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension."""
        return rms_norm(hidden_states, self.weight, self.variance_epsilon)


class _Hy4HyperConnection(hf.HYV4VLHyperConnection):
    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return ihc_pre(
            hidden_streams,
            self.fn,
            self.base,
            self.scale,
            norm_eps=self.input_norm.eps,
            hc_eps=self.hc_eps,
            hc_magnitude=self.hc_post_magnitude,
        )


class Hy4DecoderLayer(hf.HYV4VLDecoderLayer):
    """Apply independent hyper-connections around attention and feed-forward blocks."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attn_hc = _Hy4HyperConnection(config)
        self.ffn_hc = _Hy4HyperConnection(config)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Propagate sparse indices unchanged across adjacent shared layers."""
        post, reduced = self.attn_hc(hidden_states)
        attention, _, indices = self.self_attn(hidden_states=self.input_layernorm(reduced), **kwargs)
        residual = ihc_post(attention, hidden_states, post)
        post, reduced = self.ffn_hc(residual)
        output = self.mlp(self.post_attention_layernorm(reduced))
        return ihc_post(output, residual, post), indices
