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

"""Portable eager implementation for causal_lightning_indexer."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops._sparse_utils import doc_ranges
from fsdp_turbo.ops.registry import register_op


@register_op("causal_lightning_indexer", "eager")
def causal_lightning_indexer_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    actual_seq_lengths_query: torch.Tensor | None = None,
    actual_seq_lengths_key: torch.Tensor | None = None,
    use_flashinfer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score ReLU query/key products, sum weighted heads, and apply causal top-k."""
    del use_flashinfer
    if actual_seq_lengths_query is not None and actual_seq_lengths_key is not None:
        index_parts, score_parts = [], []
        for query_start, query_end, key_start, key_end in doc_ranges(actual_seq_lengths_query, actual_seq_lengths_key):
            query_len = query_end - query_start
            key_len = key_end - key_start
            query_doc = query[query_start:query_end].float()
            key_doc = key[key_start:key_end, 0].float()
            weight_doc = weights[query_start:query_end].float()
            scores = torch.einsum("qhd,kd->qhk", query_doc, key_doc).relu()
            scores = (scores * weight_doc.unsqueeze(-1)).sum(dim=1)
            query_positions = torch.arange(query_len, device=query.device).unsqueeze(1) + (key_len - query_len)
            key_positions = torch.arange(key_len, device=query.device).unsqueeze(0)
            scores = scores.masked_fill(key_positions > query_positions, float("-inf"))
            effective_topk = min(topk, key_len)
            sorted_scores, sorted_indices = scores.sort(dim=-1, descending=True, stable=True)
            selected_scores = sorted_scores[..., :effective_topk]
            selected_indices = sorted_indices[..., :effective_topk]
            selected_indices = selected_indices.masked_fill(~torch.isfinite(selected_scores), -1).to(torch.int32)
            if effective_topk < topk:
                selected_indices = F.pad(selected_indices, (0, topk - effective_topk), value=-1)
                selected_scores = F.pad(selected_scores, (0, topk - effective_topk), value=float("-inf"))
            index_parts.append(selected_indices)
            score_parts.append(selected_scores)
        return torch.cat(index_parts, dim=0), torch.cat(score_parts, dim=0)

    scores = torch.einsum("bshd,btd->bsht", query.float(), key[:, :, 0].float()).relu()
    scores = (scores * weights.float()[..., None]).sum(2)
    positions = torch.arange(scores.shape[1], device=query.device)
    key_positions = torch.arange(scores.shape[-1], device=query.device)
    scores = scores.masked_fill(key_positions[None, None, :] > positions[None, :, None], float("-inf"))
    sorted_scores, sorted_indices = scores.sort(dim=-1, descending=True, stable=True)
    effective_topk = min(topk, scores.shape[-1])
    selected_scores = sorted_scores[..., :effective_topk]
    selected_indices = sorted_indices[..., :effective_topk]
    selected_indices = selected_indices.masked_fill(~torch.isfinite(selected_scores), -1).to(torch.int32)
    if effective_topk < topk:
        selected_indices = F.pad(selected_indices, (0, topk - effective_topk), value=-1)
        selected_scores = F.pad(selected_scores, (0, topk - effective_topk), value=float("-inf"))
    return selected_indices, selected_scores
