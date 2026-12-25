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

"""Ascend NPU implementation for absorbed_sparse_flash_attention."""

import torch
import torch_npu

from fsdp_turbo.ops._sparse_utils import as_npu_nd, pad_sparse_indices_2048
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.jit_cache import ensure_catlass_cache_dir


class _CatlassSFAFunction(torch.autograd.Function):
    """BSND 16K MLA sparse attention via upstream ``flashinfer.glm_v5`` SFA/SFAG."""

    @staticmethod
    def forward(ctx, query, key, query_rope, key_rope, sparse_indices, scale):
        ensure_catlass_cache_dir()
        import flashinfer

        q_det = as_npu_nd(query, torch_npu)
        k_det = as_npu_nd(key, torch_npu)
        qr_det = as_npu_nd(query_rope, torch_npu)
        kr_det = as_npu_nd(key_rope, torch_npu)
        idx_det = pad_sparse_indices_2048(sparse_indices, torch_npu)
        scale_f = float(scale)
        out, softmax_max, softmax_sum = flashinfer.glm_v5.sparse_flash_attention(
            q_det,
            k_det,
            k_det,
            idx_det,
            scale_f,
            query_rope=qr_det,
            key_rope=kr_det,
            attention_mode=2,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q_det,
            k_det,
            qr_det,
            kr_det,
            idx_det,
            as_npu_nd(out, torch_npu),
            as_npu_nd(softmax_max, torch_npu),
            as_npu_nd(softmax_sum, torch_npu),
        )
        ctx.scale = scale_f
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, d_out, _d_max, _d_sum):
        ensure_catlass_cache_dir()
        import flashinfer

        query, key, query_rope, key_rope, sparse_indices, out, softmax_max, softmax_sum = ctx.saved_tensors
        dq, dk, dv, dqr, dkr, _ = flashinfer.glm_v5.sparse_flash_attention_grad(
            query,
            key,
            key,
            sparse_indices,
            as_npu_nd(d_out, torch_npu),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=query_rope,
            key_rope=key_rope,
            attention_mode=0,
        )
        return dq, dk + dv, dqr, dkr, None, None


class _NpuSFABsndFunction(torch.autograd.Function):
    """Native TorchNPU BSND SFA/SFAG fallback for non-16K or custom-head shapes."""

    @staticmethod
    def forward(ctx, query, key, query_rope, key_rope, sparse_indices, scale):
        q_contig = query.detach().contiguous()
        k_contig = key.detach().contiguous()
        qr_contig = query_rope.detach().contiguous()
        kr_contig = key_rope.detach().contiguous()
        idx_contig = pad_sparse_indices_2048(sparse_indices, torch_npu)
        out, softmax_max, softmax_sum, *_ = torch_npu.npu_sparse_flash_attention(
            q_contig,
            k_contig,
            k_contig,
            sparse_indices=idx_contig,
            block_table=None,
            actual_seq_lengths_query=None,
            actual_seq_lengths_kv=None,
            query_rope=qr_contig,
            key_rope=kr_contig,
            scale_value=float(scale),
            sparse_block_size=1,
            layout_query="BSND",
            layout_kv="BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q_contig, k_contig, qr_contig, kr_contig, idx_contig, out.detach(), softmax_max, softmax_sum
        )
        ctx.scale = float(scale)
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, d_out, _d_max, _d_sum):
        q_contig, k_contig, qr_contig, kr_contig, idx_contig, out, softmax_max, softmax_sum = ctx.saved_tensors
        dq, dk, dv, dqr, dkr, *_ = torch_npu.npu_sparse_flash_attention_grad(
            q_contig,
            k_contig,
            k_contig,
            idx_contig,
            d_out.detach().contiguous(),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=qr_contig,
            key_rope=kr_contig,
            layout="BSND",
            sparse_mode=3,
            attention_mode=2,
        )
        return dq, dk + dv, dqr, dkr, None, None


class _NpuSFATndFunction(torch.autograd.Function):
    """Native TorchNPU TND SFA/SFAG supporting asymmetric Q/KV prefix lengths."""

    @staticmethod
    def forward(ctx, query, key, query_rope, key_rope, sparse_indices, scale, actual_seq_qlen, actual_seq_kvlen):
        q_contig = query.contiguous()
        k_contig = key.contiguous()
        qr_contig = query_rope.contiguous()
        kr_contig = key_rope.contiguous()
        idx_contig = pad_sparse_indices_2048(sparse_indices, torch_npu)
        seq_q_ends = actual_seq_qlen.to(device=q_contig.device, dtype=torch.int32).contiguous()
        seq_kv_ends = actual_seq_kvlen.to(device=q_contig.device, dtype=torch.int32).contiguous()
        out, softmax_max, softmax_sum, *_ = torch_npu.npu_sparse_flash_attention(
            q_contig,
            k_contig,
            k_contig,
            sparse_indices=idx_contig,
            block_table=None,
            actual_seq_lengths_query=seq_q_ends,
            actual_seq_lengths_kv=seq_kv_ends,
            query_rope=qr_contig,
            key_rope=kr_contig,
            scale_value=float(scale),
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q_contig,
            k_contig,
            qr_contig,
            kr_contig,
            idx_contig,
            out.detach(),
            softmax_max,
            softmax_sum,
            seq_q_ends,
            seq_kv_ends,
        )
        ctx.scale = float(scale)
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, d_out, _d_max, _d_sum):
        (
            q_contig,
            k_contig,
            qr_contig,
            kr_contig,
            idx_contig,
            out,
            softmax_max,
            softmax_sum,
            seq_q_ends,
            seq_kv_ends,
        ) = ctx.saved_tensors
        dq, dk, dv, dqr, dkr, *_ = torch_npu.npu_sparse_flash_attention_grad(
            q_contig,
            k_contig,
            k_contig,
            idx_contig,
            d_out.contiguous(),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=qr_contig,
            key_rope=kr_contig,
            actual_seq_qlen=seq_q_ends,
            actual_seq_kvlen=seq_kv_ends,
            layout="TND",
            sparse_mode=3,
            attention_mode=2,
        )
        return dq, dk + dv, dqr, dkr, None, None, None, None


@register_op("absorbed_sparse_flash_attention", "ascendc", devices=("npu",))
def absorbed_sparse_flash_attention_ascendc(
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
    """Run absorbed MLA sparse attention via flashinfer.glm_v5 (16K BSND) or TorchNPU."""
    if actual_seq_lengths_query is not None and actual_seq_lengths_kv is not None:
        return _NpuSFATndFunction.apply(
            query,
            key,
            query_rope,
            key_rope,
            sparse_indices,
            float(scale),
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
        )
    if (
        query.ndim == 4
        and query.shape == (1, 16384, 64, 512)
        and key.shape == (1, 16384, 1, 512)
        and query.dtype == torch.bfloat16
    ):
        return _CatlassSFAFunction.apply(query, key, query_rope, key_rope, sparse_indices, scale)
    return _NpuSFABsndFunction.apply(query, key, query_rope, key_rope, sparse_indices, scale)
