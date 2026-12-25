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

"""Portable eager implementation for dual_bank_sparse_flash_mla."""

import torch

from fsdp_turbo.ops._sparse_utils import as_int_list, causal_selected_mask
from fsdp_turbo.ops.registry import register_op


def _dual_bank_segment(
    query_doc: torch.Tensor,
    query_rope_doc: torch.Tensor,
    ori_doc: torch.Tensor,
    ori_rope_doc: torch.Tensor,
    cmp_doc: torch.Tensor,
    cmp_rope_doc: torch.Tensor,
    indices_doc: torch.Tensor,
    scale: float,
    ori_win_left: int,
    ori_win_right: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    query_len, ori_len, cmp_len = query_doc.shape[0], ori_doc.shape[0], cmp_doc.shape[0]
    query_pos_ori = torch.arange(query_len, device=query_doc.device).unsqueeze(1) + (ori_len - query_len)
    key_pos_ori = torch.arange(ori_len, device=query_doc.device).unsqueeze(0)
    ori_valid = (key_pos_ori <= query_pos_ori + ori_win_right) & (key_pos_ori >= query_pos_ori - ori_win_left)
    ori_scores = (
        torch.einsum("qhd,kd->qhk", query_doc, ori_doc) + torch.einsum("qhd,kd->qhk", query_rope_doc, ori_rope_doc)
    ) * scale
    ori_scores = ori_scores.masked_fill(~ori_valid.unsqueeze(1), float("-inf"))
    cmp_valid = causal_selected_mask(indices_doc, cmp_len, query_len)
    cmp_scores = (
        torch.einsum("qhd,kd->qhk", query_doc, cmp_doc) + torch.einsum("qhd,kd->qhk", query_rope_doc, cmp_rope_doc)
    ) * scale
    cmp_scores = cmp_scores.masked_fill(~cmp_valid.unsqueeze(1), float("-inf"))
    all_valid = torch.cat((cmp_valid, ori_valid), dim=-1)
    row_valid = all_valid.any(dim=-1, keepdim=True)
    all_scores = torch.cat((cmp_scores, ori_scores), dim=-1)
    safe_scores = torch.where(row_valid.unsqueeze(1), all_scores, 0.0)
    probs = safe_scores.softmax(dim=-1).masked_fill(~all_valid.unsqueeze(1), 0.0)
    all_values = torch.cat((cmp_doc, ori_doc), dim=0)
    return torch.einsum("qhk,kd->qhd", probs, all_values).to(out_dtype)


@register_op("dual_bank_sparse_flash_mla", "eager")
def dual_bank_sparse_flash_mla_eager(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    *,
    cmp_ratio: int = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
) -> torch.Tensor:
    """Portable dual-bank SMLA reference (SWA ori_kv + TopK cmp_kv) for BSND and TND."""
    if int(cmp_ratio) != 1:
        raise NotImplementedError(f"dual_bank_sparse_flash_mla_eager requires cmp_ratio=1, got {cmp_ratio}.")

    if cu_seqlens_q is not None and cu_seqlens_ori_kv is not None and cu_seqlens_cmp_kv is not None:
        indices_2d = cmp_sparse_indices.squeeze(1) if cmp_sparse_indices.ndim == 3 else cmp_sparse_indices
        cu_query = as_int_list(cu_seqlens_q)
        cu_ori = as_int_list(cu_seqlens_ori_kv)
        cu_cmp = as_int_list(cu_seqlens_cmp_kv)
        if not (len(cu_query) == len(cu_ori) == len(cu_cmp)):
            raise ValueError(
                f"Mismatched TND cu_seqlens lengths: q={len(cu_query)}, ori={len(cu_ori)}, cmp={len(cu_cmp)}."
            )
        outputs = []
        for doc_idx in range(len(cu_query) - 1):
            query_start, query_end = cu_query[doc_idx], cu_query[doc_idx + 1]
            ori_start, ori_end = cu_ori[doc_idx], cu_ori[doc_idx + 1]
            cmp_start, cmp_end = cu_cmp[doc_idx], cu_cmp[doc_idx + 1]
            if query_end == query_start:
                continue
            outputs.append(
                _dual_bank_segment(
                    query[query_start:query_end].float(),
                    query_rope[query_start:query_end].float(),
                    ori_kv[ori_start:ori_end, 0].float(),
                    ori_key_rope[ori_start:ori_end, 0].float(),
                    cmp_kv[cmp_start:cmp_end, 0].float(),
                    cmp_key_rope[cmp_start:cmp_end, 0].float(),
                    indices_2d[query_start:query_end],
                    scale,
                    ori_win_left,
                    ori_win_right,
                    query.dtype,
                )
            )
        return torch.cat(outputs, dim=0) if outputs else query.new_empty(query.shape)

    indices_3d = cmp_sparse_indices.squeeze(2) if cmp_sparse_indices.ndim == 4 else cmp_sparse_indices
    outputs = [
        _dual_bank_segment(
            query[batch_idx].float(),
            query_rope[batch_idx].float(),
            ori_kv[batch_idx, :, 0].float(),
            ori_key_rope[batch_idx, :, 0].float(),
            cmp_kv[batch_idx, :, 0].float(),
            cmp_key_rope[batch_idx, :, 0].float(),
            indices_3d[batch_idx],
            scale,
            ori_win_left,
            ori_win_right,
            query.dtype,
        )
        for batch_idx in range(query.shape[0])
    ]
    return torch.stack(outputs, dim=0)
