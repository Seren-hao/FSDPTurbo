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

"""Step5 attention projections and dense/sliding-window execution."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all

from .configuration import Step5Config
from .context_parallel import _ShardMetadata
from .indexer import Step5IndexerMixin
from .normalization import Step5RMSNorm, Step5FP32Linear, Step5FP32LayerNorm
from .runtime import _Step5AttentionMetadata, _apply_rope, _rope_factors_for_attention, step5_flash_attention
from .sparse_attention import Step5SparseAttentionMixin


def step5_dense_attention_forward(
    module: "Step5Attention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    position_ids: torch.Tensor | None = None,
    attention_metadata: _Step5AttentionMetadata | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Step-5 dense/sliding attention in the CP patch callable contract.

    Inputs use ``[batch, heads, sequence, head_dim]``.  A CP wrapper may keep
    query local while gathering KV, or exchange local sequence for local heads
    (Ulysses/KCP).  Deriving head and sequence sizes from the tensors rather
    than the unsharded config is therefore intentional.
    ``attention_metadata`` describes the original batch only; transformed CP
    inputs retain runtime mask/position checks.
    Full-sequence Q and K share positions, with causality also constrained by
    token order. With local Q and gathered KV, position_ids give the global
    query indices into the gathered sequence.
    """
    del kwargs
    query_length = query.size(2)
    key_length = key.size(2)
    if query.size(1) % key.size(1):
        raise ValueError(
            "Step-5 attention requires query heads to be divisible by KV heads: "
            f"query_heads={query.size(1)}, kv_heads={key.size(1)}"
        )
    use_fused = module.config.ops.get("flash_attention") == "ascendc"
    fused_supported = use_fused and query.device.type == "npu" and query.dtype in (torch.bfloat16, torch.float16)
    # The compressed band mask represents only canonical, unpadded square Q/K.
    # CP-local Q, custom positions and padding retain the complete mask path.
    compressed_mask_supported = (
        fused_supported
        and module.sliding_window is not None
        and query_length == key_length
        and (attention_mask is None or attention_mask.dim() == 2)
        and (attention_mask is None or attention_mask.size(1) == key_length)
    )
    if compressed_mask_supported:
        # CP wrappers can replace masks or change sequence layout. Never apply
        # facts about the original local input to those transformed tensors.
        if (
            attention_metadata is not None
            and attention_metadata.attention_mask is attention_mask
            and attention_metadata.position_ids is position_ids
            and attention_mask.shape == (query.size(0), query_length)
        ):
            compressed_mask_supported = attention_metadata.canonical_positions and attention_metadata.no_padding
        else:
            canonical_positions = torch.arange(key_length, device=query.device).expand(query.size(0), -1)
            compressed_mask_supported = (
                position_ids is None
                or position_ids.size(-1) != query_length
                or torch.equal(position_ids, canonical_positions)
            ) and (attention_mask is None or bool(attention_mask.bool().all().item()))
    if compressed_mask_supported:
        output = step5_flash_attention(query, key, value, module.scaling, sliding_window=module.sliding_window)
        return output, None

    if position_ids is not None and position_ids.size(-1) == query_length:
        query_positions = position_ids.expand(query.size(0), -1)
    else:
        query_positions = torch.arange(query_length, device=query.device).expand(query.size(0), -1)
    full_sequence = query_length == key_length
    key_positions = query_positions if full_sequence else torch.arange(key_length, device=query.device)[None, :]
    allowed = key_positions[:, None, :] <= query_positions[:, :, None]
    if full_sequence:
        # Repeated or reset positions can still belong to later tokens.
        allowed.tril_()
    if module.sliding_window is not None:
        allowed = allowed & (query_positions[:, :, None] - key_positions[:, None, :] < module.sliding_window)

    if attention_mask is not None:
        if attention_mask.dim() == 2:
            if attention_mask.size(1) != key_length:
                raise ValueError(
                    "Step-5 CP attention requires the 2-D key mask to cover gathered KV: "
                    f"mask={tuple(attention_mask.shape)}, key_length={key_length}"
                )
            allowed = allowed & attention_mask[:, None, :].bool()
        elif attention_mask.dim() == 4:
            if attention_mask.shape[-2:] != (query_length, key_length):
                raise ValueError(
                    "Step-5 4-D attention mask does not match Q/K sequence lengths: "
                    f"mask={tuple(attention_mask.shape)}, q={query_length}, k={key_length}"
                )
            supplied = attention_mask if attention_mask.dtype == torch.bool else attention_mask >= 0
            allowed = allowed[:, None] & supplied
        else:
            raise ValueError(f"Step-5 attention_mask must be 2-D or 4-D, got {attention_mask.dim()} dimensions")

    allowed = allowed[:, None] if allowed.dim() == 3 else allowed
    if fused_supported:
        output = step5_flash_attention(
            query,
            key,
            value,
            module.scaling,
            blocked_mask=torch.logical_not(allowed.bool()),
        )
    else:
        repeats = query.size(1) // key.size(1)
        output = F.scaled_dot_product_attention(
            query,
            key.repeat_interleave(repeats, dim=1),
            value.repeat_interleave(repeats, dim=1),
            attn_mask=allowed,
            dropout_p=0.0,
            scale=module.scaling,
        )
    if attention_mask is not None and attention_mask.dim() == 2:
        query_valid = attention_mask
        if not full_sequence:
            query_valid = attention_mask.gather(1, query_positions.clamp_max(key_length - 1))
        query_valid = query_valid.bool()
        output = output * query_valid[:, None, :, None].to(output.dtype)
    return output, None


class Step5Attention(Step5IndexerMixin, Step5SparseAttentionMixin, nn.Module):
    """Step5 gated GQA with optional DSA region selection."""

    def __init__(self, config: Step5Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_attention_groups
        self.head_dim = config.head_dim
        self.heads_per_group = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.sliding_window = config.sliding_window_for(layer_idx)
        self.is_sparse = config.is_sparse_layer(layer_idx)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = Step5RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Step5RMSNorm(self.head_dim, config.rms_norm_eps)
        if config.use_head_wise_attn_gate:
            self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        else:
            self.g_proj = None
        self.rotary_width = int(round(self.head_dim * config.partial_rotary_factors[layer_idx]))
        self.rotary_width -= self.rotary_width % 2
        self.rope_theta = float(config.rope_theta[layer_idx])
        if self.is_sparse:
            sparse = config.sparse_config
            proxy = sparse.proxy_dim
            index_heads = sparse.sparse_indexer_num_heads
            self.sparse_indexer_q = nn.Linear(config.hidden_size, index_heads * proxy, bias=False)
            self.sparse_indexer_k = nn.Linear(config.hidden_size, proxy, bias=False)
            self.sparse_indexer_z = nn.Linear(config.hidden_size, proxy, bias=False)
            self.sparse_indexer_w = Step5FP32Linear(
                config.hidden_size,
                index_heads,
                bias=False,
                dtype=torch.float32,
            )
            self.sparse_indexer_q_norm = Step5RMSNorm(proxy, config.rms_norm_eps)
            self.sparse_indexer_k_norm = Step5FP32LayerNorm(
                proxy,
                eps=config.rms_norm_eps,
                dtype=torch.float32,
            )
            self.register_buffer("ssmax_s", torch.zeros(config.num_attention_heads), persistent=True)

    def _all_select_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_metadata: _Step5AttentionMetadata | None = None,
    ) -> torch.Tensor:
        output, _ = step5_dense_attention_forward(
            self,
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attention_mask=attention_mask,
            position_ids=position_ids,
            attention_metadata=attention_metadata,
        )
        return output.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_metadata: _Step5AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """Apply attention, reusing input facts only for the tensors they describe."""
        self.aux_loss = None
        if attention_metadata is not None and (
            attention_metadata.attention_mask is not attention_mask
            or attention_metadata.position_ids is not position_ids
        ):
            if isinstance(attention_metadata, _ShardMetadata):
                raise ValueError("Step5 CP requires the decoder's original mask and local position IDs")
            attention_metadata = None
        batch_size, sequence_length = hidden_states.shape[:2]
        query = self.q_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch_size, sequence_length, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch_size, sequence_length, self.num_kv_heads, self.head_dim)
        factors = (
            _rope_factors_for_attention(
                position_ids,
                self.rotary_width,
                self.rope_theta,
                query.device,
                attention_metadata,
            )
            if self.rotary_width >= 2
            else None
        )
        query = _apply_rope(self.q_norm(query), factors)
        key = _apply_rope(self.k_norm(key), factors)
        group = attention_metadata.ulysses_group if isinstance(attention_metadata, _ShardMetadata) else None
        if group is not None:
            query = ulysses_all_to_all(query, group)
            key = ulysses_all_to_all(key, group)
            value = ulysses_all_to_all(value, group)
        if self.is_sparse:
            output = self._sparse_attention(
                hidden_states, query, key, value, position_ids, attention_mask, attention_metadata
            )
        else:
            if group is not None:
                attention_metadata = attention_metadata.full
                position_ids = attention_metadata.position_ids
            output = self._all_select_attention(query, key, value, position_ids, attention_mask, attention_metadata)
        if group is not None:
            output = ulysses_all_to_all(output, group, scatter_dim=1, gather_dim=2)
        if self.g_proj is not None:
            output = output * self.g_proj(hidden_states).sigmoid().unsqueeze(-1).to(output.dtype)
        return self.o_proj(output.reshape(batch_size, sequence_length, -1))
