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

"""Portable eager implementation for absorbed_sparse_flash_attention."""

import torch

from fsdp_turbo.ops._sparse_utils import causal_selected_mask, doc_ranges
from fsdp_turbo.ops.registry import register_op


def _sparse_attention_segment(
    query_seg: torch.Tensor,
    key_seg: torch.Tensor,
    query_rope_seg: torch.Tensor,
    key_rope_seg: torch.Tensor,
    indices_seg: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_len, key_len = query_seg.shape[0], key_seg.shape[0]
    scores = (
        torch.einsum("qhd,kd->qhk", query_seg, key_seg) + torch.einsum("qhd,kd->qhk", query_rope_seg, key_rope_seg)
    ) * scale
    valid = causal_selected_mask(indices_seg, key_len, query_len)
    row_valid = valid.any(dim=-1, keepdim=True)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    safe_scores = torch.where(row_valid.unsqueeze(1), scores, 0.0)
    softmax_max = safe_scores.amax(dim=-1)
    exp_scores = torch.exp(safe_scores - softmax_max.unsqueeze(-1)).masked_fill(~valid.unsqueeze(1), 0.0)
    softmax_sum = exp_scores.sum(dim=-1)
    probs = exp_scores / softmax_sum.clamp_min(1e-12).unsqueeze(-1)
    output = torch.einsum("qhk,kd->qhd", probs, key_seg).to(out_dtype)
    return output, softmax_max, softmax_sum


@register_op("absorbed_sparse_flash_attention", "eager")
def absorbed_sparse_flash_attention_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
    *,
    actual_seq_lengths_query: torch.Tensor | None = None,
    actual_seq_lengths_kv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Portable absorbed MLA sparse attention reference for BSND and packed TND inputs."""
    if actual_seq_lengths_query is not None and actual_seq_lengths_kv is not None:
        indices_2d = sparse_indices.squeeze(1) if sparse_indices.ndim == 3 else sparse_indices
        outputs, softmax_max_list, softmax_sum_list = [], [], []
        for query_start, query_end, key_start, key_end in doc_ranges(actual_seq_lengths_query, actual_seq_lengths_kv):
            seg_out, seg_max, seg_sum = _sparse_attention_segment(
                query[query_start:query_end].float(),
                key[key_start:key_end, 0].float(),
                query_rope[query_start:query_end].float(),
                key_rope[key_start:key_end, 0].float(),
                indices_2d[query_start:query_end],
                scale,
                query.dtype,
            )
            outputs.append(seg_out)
            softmax_max_list.append(seg_max)
            softmax_sum_list.append(seg_sum)
        return (
            torch.cat(outputs, dim=0),
            torch.cat(softmax_max_list, dim=0).unsqueeze(0),
            torch.cat(softmax_sum_list, dim=0).unsqueeze(0),
        )

    indices_3d = sparse_indices.squeeze(2) if sparse_indices.ndim == 4 else sparse_indices
    outputs, softmax_max_list, softmax_sum_list = [], [], []
    for batch_idx in range(query.shape[0]):
        seg_out, seg_max, seg_sum = _sparse_attention_segment(
            query[batch_idx].float(),
            key[batch_idx, :, 0].float(),
            query_rope[batch_idx].float(),
            key_rope[batch_idx, :, 0].float(),
            indices_3d[batch_idx],
            scale,
            query.dtype,
        )
        outputs.append(seg_out)
        softmax_max_list.append(seg_max.unsqueeze(0))
        softmax_sum_list.append(seg_sum.unsqueeze(0))
    return torch.stack(outputs, dim=0), torch.stack(softmax_max_list, dim=0), torch.stack(softmax_sum_list, dim=0)
