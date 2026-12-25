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

"""Portable eager implementation for indexer_kl_loss."""

import torch

from fsdp_turbo.ops._sparse_utils import doc_ranges
from fsdp_turbo.ops.registry import register_op


@register_op("indexer_kl_loss", "eager")
def indexer_kl_loss_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    maximum: torch.Tensor,
    total: torch.Tensor,
    scale: float,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    *,
    actual_seq_qlen: list[int] | torch.Tensor | None = None,
    actual_seq_klen: list[int] | torch.Tensor | None = None,
    total_tokens: int | None = None,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recompute the detached teacher on selected support and differentiate Indexer KL."""
    del maximum, total
    epsilon = 1e-9

    if actual_seq_qlen is not None and actual_seq_klen is not None:
        indices_2d = indices.squeeze(1) if indices.ndim == 3 else indices
        valid_query_mask = None if query_mask is None else query_mask.to(device=query.device, dtype=torch.bool)
        if total_tokens is not None:
            denominator = int(total_tokens)
        elif valid_query_mask is not None:
            denominator = int(valid_query_mask.sum().item())
        else:
            denominator = int(query.shape[0])
        loss_sum = query_index.new_zeros((), dtype=torch.float32)
        for query_start, query_end, key_start, key_end in doc_ranges(actual_seq_qlen, actual_seq_klen):
            query_len = query_end - query_start
            key_len = key_end - key_start
            query_doc = query[query_start:query_end].float()
            key_doc = key[key_start:key_end, 0].float()
            query_rope_doc = query_rope[query_start:query_end].float()
            key_rope_doc = key_rope[key_start:key_end, 0].float()
            query_index_doc = query_index[query_start:query_end].float()
            key_index_doc = key_index[key_start:key_end, 0].float()
            weight_doc = weights[query_start:query_end].float()
            indices_doc = indices_2d[query_start:query_end]
            query_positions = torch.arange(query_len, device=query.device).unsqueeze(1) + (key_len - query_len)
            safe_indices = indices_doc.long().clamp(0, key_len - 1)
            valid = (indices_doc >= 0) & (indices_doc < key_len) & (indices_doc <= query_positions)
            if valid_query_mask is not None:
                valid = valid & valid_query_mask[query_start:query_end].unsqueeze(-1)
            row_valid = valid.any(-1, keepdim=True)
            with torch.no_grad():
                selected_key = key_doc[safe_indices]
                selected_key_rope = key_rope_doc[safe_indices]
                teacher = (
                    torch.einsum("qhd,qkd->qhk", query_doc, selected_key)
                    + torch.einsum("qhd,qkd->qhk", query_rope_doc, selected_key_rope)
                ) * scale
                teacher = teacher.masked_fill(~valid.unsqueeze(1), float("-inf"))
                teacher = torch.where(row_valid.unsqueeze(1), teacher, 0.0)
                target = teacher.softmax(-1).mean(1).masked_fill(~valid, 0.0)
                target = target / target.sum(-1, keepdim=True).clamp_min(epsilon)
            selected_key_index = key_index_doc[safe_indices]
            selected = (
                torch.einsum("qhd,qkd->qhk", query_index_doc, selected_key_index).relu() * weight_doc.unsqueeze(-1)
            ).sum(1)
            selected = selected.masked_fill(~valid, float("-inf"))
            selected = torch.where(row_valid, selected, 0.0)
            prediction = selected.softmax(-1)
            normal_target = target / (target.sum(-1, keepdim=True) + epsilon)
            kl_term = (normal_target.clamp_min(epsilon).log() - (prediction + epsilon).log()) * target
            loss_sum = loss_sum + kl_term.sum()
        return loss_sum / max(1, denominator)

    batch, length, heads, _ = query.shape
    safe_indices = indices.long().clamp(0, key.shape[1] - 1)
    positions = torch.arange(length, device=query.device)
    valid = (indices >= 0) & (indices < key.shape[1]) & (indices <= positions[None, :, None])
    if query_mask is not None:
        valid_query_mask = query_mask.to(device=query.device, dtype=torch.bool)
        valid = valid & valid_query_mask.unsqueeze(-1)
        denominator_t: float | torch.Tensor = valid_query_mask.sum().clamp_min(1).to(torch.float32)
    else:
        denominator_t = float(batch * length)
    row_valid = valid.any(-1, keepdim=True)
    with torch.no_grad():
        teacher = torch.einsum("bshd,btd->bsht", query.float(), key[:, :, 0].float())
        teacher += torch.einsum("bshd,btd->bsht", query_rope.float(), key_rope[:, :, 0].float())
        teacher = teacher.gather(-1, safe_indices[:, :, None, :].expand(-1, -1, heads, -1)) * scale
        teacher = teacher.masked_fill(~valid[:, :, None, :], float("-inf"))
        teacher = torch.where(row_valid.unsqueeze(2), teacher, 0.0)
        target = teacher.softmax(-1).mean(2).masked_fill(~valid, 0.0)
        target = target / target.sum(-1, keepdim=True).clamp_min(epsilon)
    index_scores = torch.einsum("bshd,btd->bsht", query_index.float(), key_index[:, :, 0].float()).relu()
    selected = (index_scores * weights.float()[..., None]).sum(2).gather(-1, safe_indices)
    selected = selected.masked_fill(~valid, float("-inf"))
    selected = torch.where(row_valid, selected, 0.0)
    prediction = selected.softmax(-1)
    normal_target = target / (target.sum(-1, keepdim=True) + epsilon)
    return ((normal_target.clamp_min(epsilon).log() - (prediction + epsilon).log()) * target).sum() / denominator_t
