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

"""Ascend NPU implementation for dual_bank_sparse_flash_mla via flashinfer.glm_v5."""

import torch
import torch.nn.functional as F
import torch_npu

from fsdp_turbo.ops._sparse_utils import as_npu_nd, pad_sparse_indices_2048
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.jit_cache import ensure_catlass_cache_dir

from .dual_bank_sparse_flash_mla_eager import dual_bank_sparse_flash_mla_eager

_SMLA_CSA_TOPK_LEN_CACHE: dict[tuple[torch.device, int, int, int], torch.Tensor] = {}
_SMLA_CSA_TND_TOPK_LEN_CACHE: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _get_smla_csa_topk_len(device: torch.device, batch: int, seq: int, topk: int) -> torch.Tensor:
    key = (device, batch, seq, topk)
    buf = _SMLA_CSA_TOPK_LEN_CACHE.get(key)
    if buf is None:
        buf = torch.full((batch, seq, 1), topk, dtype=torch.int32, device=device)
        _SMLA_CSA_TOPK_LEN_CACHE[key] = buf
    return buf


def _get_smla_csa_tnd_topk_len(device: torch.device, rows: int, topk: int) -> torch.Tensor:
    key = (device, rows, topk)
    buf = _SMLA_CSA_TND_TOPK_LEN_CACHE.get(key)
    if buf is None:
        buf = torch.full((rows, 1), topk, dtype=torch.int32, device=device)
        _SMLA_CSA_TND_TOPK_LEN_CACHE[key] = buf
    return buf


class _FlashInferSMLACSAFunction(torch.autograd.Function):
    """BSND 16K dual-bank SMLA via upstream ``flashinfer.glm_v5`` SMLA CSA/Grad."""

    @staticmethod
    def forward(ctx, query, ori_kv, cmp_kv, indices, qr, ori_r, cmp_r, scale, cmp_ratio):
        import flashinfer

        q_d = as_npu_nd(query, torch_npu)
        ori_d = as_npu_nd(ori_kv, torch_npu)
        cmp_d = as_npu_nd(cmp_kv, torch_npu)
        qr_d = as_npu_nd(qr, torch_npu)
        ori_r_d = as_npu_nd(ori_r, torch_npu)
        cmp_r_d = as_npu_nd(cmp_r, torch_npu)
        idx_d = as_npu_nd(indices, torch_npu)
        batch, seq = q_d.shape[0], q_d.shape[1]
        topk = idx_d.shape[-1]
        topk_len = as_npu_nd(_get_smla_csa_topk_len(q_d.device, batch, seq, topk), torch_npu)
        out, lse = flashinfer.glm_v5.sparse_flash_mla_csa(
            q_d,
            ori_d,
            cmp_d,
            idx_d,
            topk_len,
            qr_d,
            ori_r_d,
            cmp_r_d,
            cmp_ratio=int(cmp_ratio),
            softmax_scale=float(scale),
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q_d,
            ori_d,
            cmp_d,
            idx_d,
            qr_d,
            ori_r_d,
            cmp_r_d,
            as_npu_nd(out, torch_npu),
            as_npu_nd(lse, torch_npu),
        )
        ctx.scale = float(scale)
        ctx.cmp_ratio = int(cmp_ratio)
        return out

    @staticmethod
    def backward(ctx, d_out):
        import flashinfer

        q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, out, lse = ctx.saved_tensors
        grads = flashinfer.glm_v5.sparse_flash_mla_grad(
            q_d,
            as_npu_nd(d_out, torch_npu),
            out,
            lse,
            ori_d,
            cmp_d,
            idx_d,
            ctx.scale,
            ctx.cmp_ratio,
            query_rope=qr_d,
            ori_key_rope=ori_r_d,
            cmp_key_rope=cmp_r_d,
        )
        return grads[0], grads[1], grads[2], None, grads[6], grads[7], grads[8], None, None


class _FlashInferSMLATNDHybridFunction(torch.autograd.Function):
    """Fast TND SMLA: varlen ``flashinfer.glm_v5.sparse_flash_mla_csa`` fwd + per-doc ``sparse_flash_mla_grad`` bwd."""

    @staticmethod
    def forward(ctx, query, ori_kv, cmp_kv, indices, qr, ori_r, cmp_r, scale, cu_q, cu_ori, cu_cmp):
        import flashinfer

        q_d = as_npu_nd(query, torch_npu)
        ori_d = as_npu_nd(ori_kv, torch_npu)
        cmp_d = as_npu_nd(cmp_kv, torch_npu)
        qr_d = as_npu_nd(qr, torch_npu)
        ori_r_d = as_npu_nd(ori_r, torch_npu)
        cmp_r_d = as_npu_nd(cmp_r, torch_npu)
        idx_d = as_npu_nd(indices, torch_npu)
        rows = q_d.shape[0]
        topk = idx_d.shape[-1]
        topk_len = as_npu_nd(_get_smla_csa_tnd_topk_len(q_d.device, rows, topk), torch_npu)
        out, lse = flashinfer.glm_v5.sparse_flash_mla_csa(
            q_d,
            ori_d,
            cmp_d,
            idx_d,
            topk_len,
            qr_d,
            ori_r_d,
            cmp_r_d,
            softmax_scale=float(scale),
            return_softmax_lse=True,
            cu_seqlens_q=as_npu_nd(cu_q, torch_npu),
            cu_seqlens_ori_kv=as_npu_nd(cu_ori, torch_npu),
            cu_seqlens_cmp_kv=as_npu_nd(cu_cmp, torch_npu),
        )
        ctx.save_for_backward(
            q_d,
            ori_d,
            cmp_d,
            idx_d,
            qr_d,
            ori_r_d,
            cmp_r_d,
            as_npu_nd(out, torch_npu),
            as_npu_nd(lse, torch_npu),
        )
        ctx.scale = float(scale)
        ctx.cu_q_list = cu_q.tolist()
        ctx.cu_ori_list = cu_ori.tolist()
        ctx.cu_cmp_list = cu_cmp.tolist()
        return out

    @staticmethod
    def backward(ctx, d_out):
        import flashinfer

        q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, out, lse = ctx.saved_tensors
        dout_d = as_npu_nd(d_out, torch_npu)
        grad_query = torch.zeros_like(q_d)
        grad_ori = torch.zeros_like(ori_d)
        grad_cmp = torch.zeros_like(cmp_d)
        grad_query_rope = torch.zeros_like(qr_d)
        grad_ori_rope = torch.zeros_like(ori_r_d)
        grad_cmp_rope = torch.zeros_like(cmp_r_d)
        topk = idx_d.shape[-1]
        for doc_idx in range(len(ctx.cu_q_list) - 1):
            query_start, query_end = ctx.cu_q_list[doc_idx], ctx.cu_q_list[doc_idx + 1]
            ori_start, ori_end = ctx.cu_ori_list[doc_idx], ctx.cu_ori_list[doc_idx + 1]
            cmp_start, cmp_end = ctx.cu_cmp_list[doc_idx], ctx.cu_cmp_list[doc_idx + 1]
            if query_end == query_start:
                continue
            cmp_len = cmp_end - cmp_start
            cmp_seg = cmp_d[cmp_start:cmp_end].unsqueeze(0)
            cmp_rope_seg = cmp_r_d[cmp_start:cmp_end].unsqueeze(0)
            # Pad short cmp_kv (< 2048) on the right so sparse_flash_mla_grad hits the fused CATLASS kernel.
            pad_cmp = max(0, topk - cmp_len)
            if pad_cmp:
                cmp_seg = F.pad(cmp_seg, (0, 0, 0, 0, 0, pad_cmp))
                cmp_rope_seg = F.pad(cmp_rope_seg, (0, 0, 0, 0, 0, pad_cmp))
            grads = flashinfer.glm_v5.sparse_flash_mla_grad(
                as_npu_nd(q_d[query_start:query_end].unsqueeze(0), torch_npu),
                as_npu_nd(dout_d[query_start:query_end].unsqueeze(0), torch_npu),
                as_npu_nd(out[query_start:query_end].unsqueeze(0), torch_npu),
                as_npu_nd(lse[:, query_start:query_end].unsqueeze(0), torch_npu),
                as_npu_nd(ori_d[ori_start:ori_end].unsqueeze(0), torch_npu),
                as_npu_nd(cmp_seg, torch_npu),
                as_npu_nd(idx_d[query_start:query_end].unsqueeze(0), torch_npu),
                ctx.scale,
                1,
                query_rope=as_npu_nd(qr_d[query_start:query_end].unsqueeze(0), torch_npu),
                ori_key_rope=as_npu_nd(ori_r_d[ori_start:ori_end].unsqueeze(0), torch_npu),
                cmp_key_rope=as_npu_nd(cmp_rope_seg, torch_npu),
            )
            grad_query[query_start:query_end] = grads[0][0]
            grad_ori[ori_start:ori_end] = grads[1][0]
            grad_cmp[cmp_start:cmp_end] = grads[2][0, :cmp_len]
            grad_query_rope[query_start:query_end] = grads[6][0]
            grad_ori_rope[ori_start:ori_end] = grads[7][0]
            grad_cmp_rope[cmp_start:cmp_end] = grads[8][0, :cmp_len]
        return (
            grad_query,
            grad_ori,
            grad_cmp,
            None,
            grad_query_rope,
            grad_ori_rope,
            grad_cmp_rope,
            None,
            None,
            None,
            None,
        )


@register_op("dual_bank_sparse_flash_mla", "ascendc", devices=("npu",))
def dual_bank_sparse_flash_mla_ascendc(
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
    """Run absorbed dual-bank MLA sparse attention via flashinfer.glm_v5, falling back to eager otherwise."""
    ratio = int(cmp_ratio)

    if cu_seqlens_q is not None and cu_seqlens_ori_kv is not None and cu_seqlens_cmp_kv is not None:
        is_supported = (
            not torch.are_deterministic_algorithms_enabled()
            and ratio == 1
            and (int(ori_win_left), int(ori_win_right)) == (127, 0)
            and query.ndim == 3
            and query.shape[1:] == (64, 512)
            and ori_kv.ndim == 3
            and ori_kv.shape[1:] == (1, 512)
            and cmp_kv.ndim == 3
            and cmp_kv.shape[1:] == (1, 512)
            and query.dtype == torch.bfloat16
        )
        if is_supported:
            ensure_catlass_cache_dir()
            idx_det = pad_sparse_indices_2048(cmp_sparse_indices, torch_npu)
            cu_q = cu_seqlens_q.to(device=query.device, dtype=torch.int32).contiguous()
            cu_ori = cu_seqlens_ori_kv.to(device=query.device, dtype=torch.int32).contiguous()
            cu_cmp = cu_seqlens_cmp_kv.to(device=query.device, dtype=torch.int32).contiguous()
            return _FlashInferSMLATNDHybridFunction.apply(
                query.contiguous(),
                ori_kv.contiguous(),
                cmp_kv.contiguous(),
                idx_det,
                query_rope.contiguous(),
                ori_key_rope.contiguous(),
                cmp_key_rope.contiguous(),
                float(scale),
                cu_q,
                cu_ori,
                cu_cmp,
            )
        return dual_bank_sparse_flash_mla_eager(
            query,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            query_rope,
            ori_key_rope,
            cmp_key_rope,
            scale,
            cmp_ratio=ratio,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
        )

    is_supported = (
        ratio == 1
        and (int(ori_win_left), int(ori_win_right)) == (127, 0)
        and query.shape == (1, 16384, 64, 512)
        and ori_kv.shape == (1, 16384, 1, 512)
        and cmp_kv.shape == (1, 16384, 1, 512)
        and query.dtype == torch.bfloat16
    )
    if is_supported:
        ensure_catlass_cache_dir()
        idx_det = pad_sparse_indices_2048(cmp_sparse_indices, torch_npu)
        return _FlashInferSMLACSAFunction.apply(
            query.contiguous(),
            ori_kv.contiguous(),
            cmp_kv.contiguous(),
            idx_det,
            query_rope.contiguous(),
            ori_key_rope.contiguous(),
            cmp_key_rope.contiguous(),
            float(scale),
            ratio,
        )
    return dual_bank_sparse_flash_mla_eager(
        query,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        query_rope,
        ori_key_rope,
        cmp_key_rope,
        scale,
        cmp_ratio=ratio,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
    )
