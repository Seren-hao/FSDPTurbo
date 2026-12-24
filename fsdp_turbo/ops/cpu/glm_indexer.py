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
"""Portable reference for GLM53's equal-length selected-support Indexer objective."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("glm_lightning_indexer", "cpu")
def lightning_indexer_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score ReLU query/key products, then sum weighted heads and apply causal top-k."""
    scores = torch.einsum("bshd,btd->bsht", query.float(), key[:, :, 0].float()).relu()
    scores = (scores * weights.float()[..., None]).sum(2)
    positions = torch.arange(scores.shape[1], device=query.device)
    keys = torch.arange(scores.shape[-1], device=query.device)
    scores = scores.masked_fill(keys[None, None, :] > positions[None, :, None], float("-inf"))
    sorted_scores, sorted_indices = scores.sort(dim=-1, descending=True, stable=True)
    k = min(topk, scores.shape[-1])
    selected_scores, indices = sorted_scores[..., :k], sorted_indices[..., :k]
    indices = indices.masked_fill(~torch.isfinite(selected_scores), -1)
    return indices.to(torch.int32), selected_scores


@register_op("glm_indexer_kl_loss", "cpu")
def indexer_kl_loss_cpu(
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
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recompute the detached teacher on selected support and differentiate Indexer KL.

    This small-tensor reference follows the LLM reference's epsilon convention;
    it is a functional fallback, not NPU numerical-equivalence certification.
    Queries with no valid selected keys (or masked out by ``query_mask``) contribute
    zero to the valid-token mean and receive zero Indexer gradients.
    """
    batch, length, heads, _ = query.shape
    safe = indices.long().clamp(0, key.shape[1] - 1)
    positions = torch.arange(length, device=query.device)
    valid = (indices >= 0) & (indices < key.shape[1]) & (indices <= positions[None, :, None])
    if query_mask is not None:
        q_mask = query_mask.to(device=query.device, dtype=torch.bool)
        valid = valid & q_mask.unsqueeze(-1)
        denom = q_mask.sum().clamp_min(1).to(torch.float32)
    else:
        denom = float(batch * length)
    row_valid = valid.any(-1, keepdim=True)
    with torch.no_grad():
        teacher = torch.einsum("bshd,btd->bsht", query.float(), key[:, :, 0].float())
        teacher += torch.einsum("bshd,btd->bsht", query_rope.float(), key_rope[:, :, 0].float())
        teacher = teacher.gather(-1, safe[:, :, None, :].expand(-1, -1, heads, -1)) * scale
        teacher = teacher.masked_fill(~valid[:, :, None, :], float("-inf"))
        teacher = torch.where(row_valid.unsqueeze(2), teacher, 0.0)
        target = teacher.softmax(-1).mean(2).masked_fill(~valid, 0.0)
        target = target / target.sum(-1, keepdim=True).clamp_min(1e-9)
    index_scores = torch.einsum("bshd,btd->bsht", query_index.float(), key_index[:, :, 0].float()).relu()
    selected = (index_scores * weights.float()[..., None]).sum(2).gather(-1, safe)
    selected = selected.masked_fill(~valid, float("-inf"))
    selected = torch.where(row_valid, selected, 0.0)
    prediction = selected.softmax(-1)
    epsilon = 1e-9
    normal_target = target / (target.sum(-1, keepdim=True) + epsilon)
    return ((normal_target.clamp_min(epsilon).log() - (prediction + epsilon).log()) * target).sum() / denom


def _as_int_list(seq) -> list[int]:
    return [int(x) for x in (seq.tolist() if isinstance(seq, torch.Tensor) else seq)]


def _doc_ranges(actual_q, actual_k) -> list[tuple[int, int, int, int]]:
    q_ends = _as_int_list(actual_q)
    k_ends = _as_int_list(actual_k)
    if len(q_ends) != len(k_ends):
        raise ValueError(f"Mismatched TND document counts: q={len(q_ends)} vs k={len(k_ends)}")
    ranges = []
    q0 = k0 = 0
    for qe, ke in zip(q_ends, k_ends):
        ranges.append((q0, qe, k0, ke))
        q0, k0 = qe, ke
    return ranges


def _tnd_valid_mask(indices: torch.Tensor, kv_len: int, q_len: int) -> torch.Tensor:
    mask = torch.zeros((q_len, kv_len + 1), dtype=torch.bool, device=indices.device)
    good = (indices >= 0) & (indices < kv_len)
    pos = torch.where(good, indices.long(), torch.full_like(indices, kv_len, dtype=torch.long))
    mask.scatter_(1, pos, True)
    mask = mask[:, :kv_len]
    q_pos = torch.arange(q_len, device=indices.device).unsqueeze(1) + (kv_len - q_len)
    k_pos = torch.arange(kv_len, device=indices.device).unsqueeze(0)
    return mask & (k_pos <= q_pos)


@register_op("glm_lightning_indexer_tnd", "cpu")
def lightning_indexer_tnd_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable per-document causal top-k reference for packed TND inputs (sparse_mode=3)."""
    idx_parts, score_parts = [], []
    for qs, qe, ks, ke in _doc_ranges(actual_seq_lengths_query, actual_seq_lengths_key):
        lq, lk = qe - qs, ke - ks
        qd, kd, wd = query[qs:qe].float(), key[ks:ke, 0].float(), weights[qs:qe].float()
        scores = torch.einsum("qhd,kd->qhk", qd, kd).relu()
        scores = (scores * wd.unsqueeze(-1)).sum(dim=1)
        q_pos = torch.arange(lq, device=query.device).unsqueeze(1) + (lk - lq)
        k_pos = torch.arange(lk, device=query.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        k_eff = min(topk, lk)
        sorted_s, sorted_i = scores.sort(dim=-1, descending=True, stable=True)
        vals, idx = sorted_s[..., :k_eff], sorted_i[..., :k_eff]
        idx = idx.masked_fill(~torch.isfinite(vals), -1).to(torch.int32)
        if k_eff < topk:
            idx = torch.nn.functional.pad(idx, (0, topk - k_eff), value=-1)
            vals = torch.nn.functional.pad(vals, (0, topk - k_eff), value=float("-inf"))
        idx_parts.append(idx)
        score_parts.append(vals)
    return torch.cat(idx_parts, dim=0), torch.cat(score_parts, dim=0)


@register_op("glm_sparse_flash_attention_tnd", "cpu")
def sparse_flash_attention_tnd_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Portable per-document absorbed MLA sparse attention reference for packed TND inputs."""
    idx_2d = sparse_indices.squeeze(1) if sparse_indices.ndim == 3 else sparse_indices
    outs, smaxs, ssums = [], [], []
    for qs, qe, ks, ke in _doc_ranges(actual_seq_lengths_query, actual_seq_lengths_kv):
        lq, lk = qe - qs, ke - ks
        qd, kd = query[qs:qe].float(), key[ks:ke, 0].float()
        qrd, krd = query_rope[qs:qe].float(), key_rope[ks:ke, 0].float()
        scores = (torch.einsum("qhd,kd->qhk", qd, kd) + torch.einsum("qhd,kd->qhk", qrd, krd)) * scale
        valid = _tnd_valid_mask(idx_2d[qs:qe], lk, lq)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        m = scores.amax(dim=-1)
        exp_s = torch.exp(scores - m.unsqueeze(-1))
        s = exp_s.sum(dim=-1)
        p = exp_s / s.unsqueeze(-1)
        outs.append(torch.einsum("qhk,kd->qhd", p, kd).to(query.dtype))
        smaxs.append(m)
        ssums.append(s)
    return (
        torch.cat(outs, dim=0),
        torch.cat(smaxs, dim=0).unsqueeze(0),
        torch.cat(ssums, dim=0).unsqueeze(0),
    )


@register_op("glm_sparse_flash_mla_tnd", "cpu")
def sparse_flash_mla_tnd_cpu(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_ori_kv: torch.Tensor,
    cu_seqlens_cmp_kv: torch.Tensor,
    cmp_ratio: int = 1,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
) -> torch.Tensor:
    """Portable dual-bank SMLA reference (SWA ori_kv + TopK cmp_kv) for packed TND inputs."""
    del cmp_ratio
    idx_2d = cmp_sparse_indices.squeeze(1) if cmp_sparse_indices.ndim == 3 else cmp_sparse_indices
    cu_q = _as_int_list(cu_seqlens_q)
    cu_ori = _as_int_list(cu_seqlens_ori_kv)
    cu_cmp = _as_int_list(cu_seqlens_cmp_kv)
    outs = []
    for d in range(len(cu_q) - 1):
        qs, qe = cu_q[d], cu_q[d + 1]
        os_, oe = cu_ori[d], cu_ori[d + 1]
        cs, ce = cu_cmp[d], cu_cmp[d + 1]
        lq, lo, lc = qe - qs, oe - os_, ce - cs
        qd, qrd = query[qs:qe].float(), query_rope[qs:qe].float()
        od, ord_ = ori_kv[os_:oe, 0].float(), ori_key_rope[os_:oe, 0].float()
        cd, crd = cmp_kv[cs:ce, 0].float(), cmp_key_rope[cs:ce, 0].float()
        q_pos_ori = torch.arange(lq, device=query.device).unsqueeze(1) + (lo - lq)
        k_pos_ori = torch.arange(lo, device=query.device).unsqueeze(0)
        ori_valid = (k_pos_ori <= q_pos_ori + ori_win_right) & (k_pos_ori >= q_pos_ori - ori_win_left)
        s_ori = (torch.einsum("qhd,kd->qhk", qd, od) + torch.einsum("qhd,kd->qhk", qrd, ord_)) * scale
        s_ori = s_ori.masked_fill(~ori_valid.unsqueeze(1), float("-inf"))
        cmp_valid = _tnd_valid_mask(idx_2d[qs:qe], lc, lq)
        s_cmp = (torch.einsum("qhd,kd->qhk", qd, cd) + torch.einsum("qhd,kd->qhk", qrd, crd)) * scale
        s_cmp = s_cmp.masked_fill(~cmp_valid.unsqueeze(1), float("-inf"))
        all_s = torch.cat((s_cmp, s_ori), dim=-1)
        all_v = torch.cat((cd, od), dim=0)
        p = all_s.softmax(dim=-1)
        outs.append(torch.einsum("qhk,kd->qhd", p, all_v).to(query.dtype))
    return torch.cat(outs, dim=0)


@register_op("glm_indexer_kl_loss_tnd", "cpu")
def indexer_kl_loss_tnd_cpu(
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
    actual_seq_qlen: list[int] | torch.Tensor,
    actual_seq_klen: list[int] | torch.Tensor,
    total_tokens: int | None = None,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable per-document selected-support Indexer KL reference for packed TND inputs."""
    del maximum, total
    idx_2d = indices.squeeze(1) if indices.ndim == 3 else indices
    q_mask = None if query_mask is None else query_mask.to(device=query.device, dtype=torch.bool)
    if total_tokens is not None:
        denom = int(total_tokens)
    elif q_mask is not None:
        denom = int(q_mask.sum().item())
    else:
        denom = int(query.shape[0])
    loss_sum = query_index.new_zeros((), dtype=torch.float32)
    epsilon = 1e-9
    for qs, qe, ks, ke in _doc_ranges(actual_seq_qlen, actual_seq_klen):
        lq, lk = qe - qs, ke - ks
        qd, kd = query[qs:qe].float(), key[ks:ke, 0].float()
        qrd, krd = query_rope[qs:qe].float(), key_rope[ks:ke, 0].float()
        qid, kid, wd = query_index[qs:qe].float(), key_index[ks:ke, 0].float(), weights[qs:qe].float()
        idxd = idx_2d[qs:qe]
        q_pos = torch.arange(lq, device=query.device).unsqueeze(1) + (lk - lq)
        safe = idxd.long().clamp(0, lk - 1)
        valid = (idxd >= 0) & (idxd < lk) & (idxd <= q_pos)
        if q_mask is not None:
            valid = valid & q_mask[qs:qe].unsqueeze(-1)
        row_valid = valid.any(-1, keepdim=True)
        with torch.no_grad():
            sel_k = kd[safe]
            sel_kr = krd[safe]
            teacher = (torch.einsum("qhd,qkd->qhk", qd, sel_k) + torch.einsum("qhd,qkd->qhk", qrd, sel_kr)) * scale
            teacher = teacher.masked_fill(~valid.unsqueeze(1), float("-inf"))
            teacher = torch.where(row_valid.unsqueeze(1), teacher, 0.0)
            target = teacher.softmax(-1).mean(1).masked_fill(~valid, 0.0)
            target = target / target.sum(-1, keepdim=True).clamp_min(epsilon)
        sel_ki = kid[safe]
        selected = (torch.einsum("qhd,qkd->qhk", qid, sel_ki).relu() * wd.unsqueeze(-1)).sum(1)
        selected = selected.masked_fill(~valid, float("-inf"))
        selected = torch.where(row_valid, selected, 0.0)
        prediction = selected.softmax(-1)
        normal_target = target / (target.sum(-1, keepdim=True) + epsilon)
        loss_sum = loss_sum + ((normal_target.clamp_min(epsilon).log() - (prediction + epsilon).log()) * target).sum()
    return loss_sum / max(1, denom)
