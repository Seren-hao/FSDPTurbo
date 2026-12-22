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

"""Absorbed Hy4 MLA and per-image vision attention for causal training."""

import torch
from torch.nn import functional as F
from transformers.models.hy_v4_vl import modeling_hy_v4_vl as hf

from fsdp_turbo.ops.config import OpsConfig
from fsdp_turbo.ops.flash_attention import flash_attention
from fsdp_turbo.ops.lightning_indexer import lightning_indexer
from fsdp_turbo.ops.sigmoid_gate import sigmoid_gate
from fsdp_turbo.ops.sparse_flash_attention import sparse_flash_attention
from fsdp_turbo.ops.transpose_batch_matmul import transpose_batch_matmul

try:
    from .mrope import rotate_pair
except ImportError:
    rotate_pair = None


def _get_ops(config) -> OpsConfig:
    ops = getattr(config, "ops", None)
    return ops if isinstance(ops, OpsConfig) else OpsConfig(**(ops or {}))


def _rotate(config, query, key, embeddings):
    if getattr(config, "use_fused_mrope", False) and rotate_pair is not None:
        rotated = rotate_pair(query, key, *embeddings)
        if rotated is not None:
            return rotated
    return hf.apply_rotary_pos_emb(query, key, *embeddings, unsqueeze_dim=2)


def _project(x, weight, transpose=False):
    result = transpose_batch_matmul(x.flatten(0, 1), weight, transpose)
    return result.unflatten(0, x.shape[:2])


def _vision_sdpa(query, key, value, ends):
    def attend(q, k, v):
        return F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)).transpose(0, 1)

    if ends is None:
        return attend(query, key, value)
    return torch.cat(
        [attend(query[start:end], key[start:end], value[start:end]) for start, end in zip((0,) + ends, ends)]
    )


class Hy4VisionAttention(hf.HYV4VLVisionAttention):
    """Keep image boundaries when vision patches are packed together."""

    def __init__(self, config: hf.HYV4VLVisionConfig, *, backend: str | None = None) -> None:
        super().__init__(config)
        self.backend = backend

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int | None = None, **kwargs
    ) -> tuple[torch.Tensor, None]:
        """Run one bidirectional attention per image."""
        shape = (-1, self.num_heads, self.head_dim)
        ends = None if cu_seqlens.numel() == 2 else tuple(cu_seqlens[1:].tolist())
        query = self.q_proj(hidden_states).reshape(shape)
        key = self.k_proj(hidden_states).reshape(shape)
        value = self.v_proj(hidden_states).reshape(shape)
        if self.backend != "eager" and (query.dtype != torch.bfloat16 or self.head_dim > 512):
            output = _vision_sdpa(query, key, value, ends)
        else:
            if ends is None:
                query, key, value = (tensor.unsqueeze(0) for tensor in (query, key, value))
            output = flash_attention(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                self.num_heads,
                "BSND" if ends is None else "TND",
                scale=self.scaling,
                actual_seq_qlen=ends,
                actual_seq_kvlen=ends,
            )[0]
        return self.o_proj(output.reshape_as(hidden_states)), None


class Hy4Indexer(hf.HYV4VLIndexer):
    """Inherit the native forward and expose fused key selection for Hy4 attention."""

    def __init__(self, config: hf.HYV4VLTextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.backend = _get_ops(config).lightning_indexer

    @torch.no_grad()
    def select_topk(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Select causal keys with Lightning Indexer, leaving unused slots at -1."""
        query = self.wq_b(q_resid).unflatten(-1, (self.n_heads, self.head_dim))
        key = self.k_norm(self.wk(hidden_states).to(self.k_norm.weight.dtype)).to(query.dtype).unsqueeze(2)
        widths = (self.head_dim - self.qk_rope_head_dim, self.qk_rope_head_dim)
        q, qr = query.split(widths, dim=-1)
        k, kr = key.split(widths, dim=-1)
        qr, kr = _rotate(self.config, qr, kr, position_embeddings)
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        weights = weights * self.n_heads**-0.5 * self.softmax_scale
        if self.backend != "eager" and query.device.type == "npu":
            weights = weights.to(query.dtype)
        indices = lightning_indexer(torch.cat((q, qr), -1), torch.cat((k, kr), -1).squeeze(2), weights, self.index_topk)
        return indices.squeeze(2).int()


class Hy4Attention(hf.HYV4VLAttention):
    """Run sparse attention without expanding the shared key/value latent."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        ops = _get_ops(config)
        self.use_projection = ops.transpose_batch_matmul is not None
        self.use_gate = ops.sigmoid_gate is not None
        self.fuse_sinks = getattr(config, "use_fused_sfa_sink", False)
        if self.indexer is not None and getattr(config, "use_fused_lightning_indexer", False):
            self.indexer = Hy4Indexer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: hf.Cache | None = None,
        position_ids: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        """Return projected states, no attention weights and int32 indices [B, S, K].

        Full layers select new keys and pad invalid slots with -1. Shared layers
        reuse and forward prev_topk_indices unchanged until the next full layer.
        """
        if cache is not None or self.attention_dropout:
            raise ValueError("Hy4 SFA requires training without cache or attention dropout.")
        batch, length, _ = hidden_states.shape
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(q_resid).view(batch, length, self.num_heads, self.qk_head_dim)
        q, qr = query.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        latent = self.kv_a_layernorm(kv).unsqueeze(2)
        qr, kr = _rotate(self.config, qr, kr.unsqueeze(2), position_embeddings)
        indices = prev_topk_indices
        if isinstance(self.indexer, Hy4Indexer):
            indices = self.indexer.select_topk(hidden_states, q_resid, position_embeddings)
        elif self.indexer is not None:
            indices = self.indexer(hidden_states, q_resid, position_embeddings, attention_mask[:, 0], position_ids)
            # Native topk fills short rows with masked future positions.
            positions = torch.arange(length, device=indices.device).view(1, -1, 1)
            indices = indices.masked_fill(indices > positions, -1)
            # Keep the configured selection width on short training examples.
            if indices.size(-1) < self.indexer.index_topk:
                indices = F.pad(indices, (0, self.indexer.index_topk - indices.size(-1)), value=-1)
        if indices is None:
            raise ValueError("Shared Hy4 attention requires indices from a full layer.")
        projection = self.kv_b_proj.weight.view(self.num_heads, -1, self.kv_lora_rank)
        wk, wv = projection.split((self.qk_nope_head_dim, self.v_head_dim), dim=1)
        absorbed = _project(q, wk) if self.use_projection else torch.einsum("bsnh,nhd->bsnd", q, wk)
        output = sparse_flash_attention(
            absorbed,
            latent,
            latent,
            indices,
            self.scaling,
            rope_head_dim=self.qk_rope_head_dim,
            query_rope=qr,
            key_rope=kr,
            sinks=self.sinks,
            fuse_sinks=self.fuse_sinks,
        )
        values = (
            _project(output, wv, transpose=True) if self.use_projection else torch.einsum("bsnd,nhd->bsnh", output, wv)
        )
        values = values.flatten(2)
        gate = self.gate_proj(hidden_states)
        gated = sigmoid_gate(values, gate) if self.use_gate else values * gate.sigmoid()
        return self.o_proj(gated), None, indices
