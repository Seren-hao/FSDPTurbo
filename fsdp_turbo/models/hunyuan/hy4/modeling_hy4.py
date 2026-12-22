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

"""Hy4-VL training components for the released multimodal checkpoint."""

from functools import wraps
import logging

import torch
from torch.nn import functional as F
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import (
    HYV4VLConfig,
    HYV4VLExperts,
    HYV4VLForConditionalGeneration,
    HYV4VLRotaryEmbedding,
    HYV4VLVisionPatchEmbed,
)

from fsdp_turbo.ops import set_ops_backend_config
from fsdp_turbo.utils.log import print_rank

from .attention import Hy4Attention, Hy4VisionAttention, _get_ops
from .layers import Hy4DecoderLayer, Hy4Experts, Hy4MLP, Hy4RMSNorm, Hy4Router


def _configure_layer(layer, text, index, ops):
    use_swiglu = getattr(text, "use_fused_swiglu", False)
    if ops.ihc_pre is not None:
        layer = Hy4DecoderLayer(text, index)
    if getattr(text, "use_sparse_flash_attn", False):
        layer.self_attn = Hy4Attention(text, index)
    if ops.rms_norm is not None:
        layer.input_layernorm = Hy4RMSNorm(text.hidden_size, text.rms_norm_eps)
        layer.post_attention_layernorm = Hy4RMSNorm(text.hidden_size, text.rms_norm_eps)
        layer.self_attn.q_a_layernorm = Hy4RMSNorm(text.q_lora_rank, text.rms_norm_eps)
        layer.self_attn.kv_a_layernorm = Hy4RMSNorm(text.kv_lora_rank, text.rms_norm_eps)
    if isinstance(getattr(layer.mlp, "experts", None), HYV4VLExperts):
        layer.mlp.experts = Hy4Experts(text)
        if ops.moe_gating_topk is not None:
            layer.mlp.gate = Hy4Router(text)
        if use_swiglu:
            layer.mlp.shared_experts = Hy4MLP(text, text.moe_intermediate_size * text.n_shared_experts)
    elif use_swiglu:
        layer.mlp = Hy4MLP(text)
    return layer


class _Hy4RotaryEmbedding(HYV4VLRotaryEmbedding):
    def _apply(self, fn, recurse=True):
        # Keep the original FP32 frequencies across model-wide dtype casts.
        inv_freq, original = self.inv_freq, self.original_inv_freq
        super()._apply(fn, recurse=recurse)
        self.inv_freq = inv_freq.to(device=self.inv_freq.device)
        self.original_inv_freq = original.to(device=self.original_inv_freq.device)
        return self


class _Hy4VisionPatchEmbed(HYV4VLVisionPatchEmbed):
    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Interpolate the learned patch grid in contiguous NCHW layout."""
        edge = self.position_edge
        grid = self.position_embedding.weight[1:].view(edge, edge, self.embed_dim)
        # Deterministic interpolation cannot restore channels-last strides on every backend.
        grid = grid.permute(2, 0, 1).unsqueeze(0).contiguous().float()
        positions = F.interpolate(
            grid,
            scale_factor=((int(height) + 0.1) / edge, (int(width) + 0.1) / edge),
            mode=self.config.interpolate_mode,
            align_corners=False,
        )
        return positions.flatten(2).transpose(1, 2).to(embeddings.dtype)


class Hy4ForConditionalGeneration(HYV4VLForConditionalGeneration):
    """Use the native Hy4-VL decoder, sparse index sharing and causal language loss."""

    def __init__(self, config: HYV4VLConfig) -> None:
        super().__init__(config)
        self.model.vision_tower.embeddings = _Hy4VisionPatchEmbed(config.vision_config)
        text = config.text_config
        ops = _get_ops(text)
        self.use_sfa = getattr(text, "use_sparse_flash_attn", False)
        sfa_flags = ("use_fused_lightning_indexer", "use_fused_mrope", "use_fused_sfa_sink")
        if not self.use_sfa and (
            any(getattr(text, flag, False) for flag in sfa_flags)
            or ops.transpose_batch_matmul is not None
            or ops.sigmoid_gate is not None
        ):
            raise ValueError("Hy4 sparse attention options require use_sparse_flash_attn=True.")
        if (ops.ihc_pre is None) != (ops.ihc_post is None):
            raise ValueError("Configure ihc_pre and ihc_post together.")
        if getattr(text, "ops", None) is not None:
            set_ops_backend_config(ops)
        print_rank(
            logging.getLogger(__name__).info,
            f"Hy4 attention: text={('absorbed SFA/' + (ops.sparse_flash_attention or 'auto')) if self.use_sfa else 'native'}, "
            f"vision={ops.flash_attention or 'native'}",
        )
        if ops.flash_attention is not None:
            for block in self.model.vision_tower.layers:
                block.self_attn = Hy4VisionAttention(config.vision_config, backend=ops.flash_attention)
        decoder = self.model.language_model
        decoder.rotary_emb = _Hy4RotaryEmbedding(text)
        for index, layer in enumerate(decoder.layers):
            decoder.layers[index] = _configure_layer(layer, text, index, ops)
        if ops.rms_norm is not None:
            decoder.norm = Hy4RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.post_init()

    @wraps(HYV4VLForConditionalGeneration.forward)
    def forward(self, *args, **kwargs):
        """Accept only unpacked, right-padded masks on the causal sparse path."""
        attention_mask = args[1] if len(args) > 1 else kwargs.get("attention_mask")
        position_ids = args[2] if len(args) > 2 else kwargs.get("position_ids")
        if self.use_sfa and position_ids is not None and position_ids.ndim == 3 and position_ids.size(0) == 4:
            # Only the first of four axes carries document boundaries. The spatial axes can reset.
            breaks = position_ids[0].diff(dim=-1) != 1
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                breaks = breaks & attention_mask[:, 1:].bool()
            if breaks.any():
                raise ValueError("Hy4 SFA does not support packed text positions.")
        if self.use_sfa and attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError("Hy4 SFA requires an unpacked 2-D token mask.")
            valid = attention_mask.bool()
            if not (valid[:, 0].all() & (valid[:, :-1] | ~valid[:, 1:]).all()):
                raise ValueError("Hy4 SFA only supports right padding.")
        return super().forward(*args, **kwargs)


# Transformers skips native checkpoint conversions for external subclasses.
register_checkpoint_conversion_mapping(
    Hy4ForConditionalGeneration.__name__, get_checkpoint_conversion_mapping("hy_v4_vl")
)
