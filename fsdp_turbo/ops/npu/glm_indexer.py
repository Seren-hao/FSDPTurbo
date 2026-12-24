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
"""NPU GLM53/GLM54 kernels, including CATLASS DSL LI, SFA, and SMLA."""

import torch
import torch.nn.functional as F
import torch_npu

from fsdp_turbo.ops.cpu.glm_indexer import indexer_kl_loss_cpu, indexer_kl_loss_tnd_cpu
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.jit_cache import ensure_catlass_cache_dir


@register_op("glm_lightning_indexer", "npu")
def lightning_indexer_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select causal top-k with the native BSND fused Indexer."""
    indices, scores = torch_npu.npu_lightning_indexer(
        query.contiguous().to(torch.bfloat16),
        key.contiguous().to(torch.bfloat16),
        weights.contiguous().to(torch.bfloat16),
        actual_seq_lengths_query=None,
        actual_seq_lengths_key=None,
        layout_query="BSND",
        layout_key="BSND",
        sparse_count=topk,
        sparse_mode=3,
        return_value=True,
    )
    return indices.squeeze(2).to(torch.int32), scores.squeeze(2)


class _IndexerKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        query_index,
        key_index,
        weights,
        indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        query_mask,
    ):
        slig_indices = indices
        q_mask = None
        if query_mask is not None:
            q_mask = query_mask.to(device=indices.device, dtype=torch.bool)
            slig_indices = indices.masked_fill(~q_mask.unsqueeze(-1), -1)
        grad_query, grad_key, grad_weights, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query,
            key,
            query_index,
            key_index,
            weights,
            slig_indices.unsqueeze(2).contiguous().to(torch.int32),
            maximum,
            total,
            scale_value=scale,
            query_rope=query_rope,
            key_rope=key_rope,
            actual_seq_qlen=None,
            actual_seq_klen=None,
            layout="BSND",
            sparse_mode=3,
            pre_tokens=1048576,
            next_tokens=0,
        )
        if q_mask is not None:
            grad_query = grad_query * q_mask[..., None, None].to(grad_query.dtype)
            grad_weights = grad_weights * q_mask[..., None].to(grad_weights.dtype)
        ctx.save_for_backward(grad_query, grad_key, grad_weights)
        return loss[0] if isinstance(loss, (list, tuple)) else loss

    @staticmethod
    def backward(ctx, loss_gradient):
        gradients = tuple(value * loss_gradient for value in ctx.saved_tensors)
        return (None, None, *gradients, None, None, None, None, None, None, None)


@register_op("glm_indexer_kl_loss", "npu")
def indexer_kl_loss_npu(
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
    """Normalize the fused raw KL by valid tokens (or B*S), padding topK to a 1024-aligned NPU tile."""
    topk = indices.shape[-1]
    if topk <= 0 or topk > 8192 or query.shape[2] not in (32, 48, 64, 96, 128):
        return indexer_kl_loss_cpu(
            query,
            key,
            query_index,
            key_index,
            weights,
            indices,
            maximum,
            total,
            scale,
            query_rope,
            key_rope,
            query_mask=query_mask,
        )
    pad = (-topk) % 1024
    padded_indices = F.pad(indices, (0, pad), value=-1) if pad else indices
    loss = _IndexerKL.apply(
        query,
        key,
        query_index,
        key_index,
        weights,
        padded_indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        query_mask,
    )
    if query_mask is not None:
        denom = query_mask.to(device=loss.device, dtype=torch.bool).sum().clamp_min(1).to(loss.dtype)
        return loss / denom
    return loss / (query.shape[0] * query.shape[1])


def _as_npu_nd(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous row-major ND (ACL_FORMAT_ND=2) tensor required by ``flashinfer.glm_v5``."""
    t = tensor.detach().contiguous()
    if t.device.type == "npu":
        get_fmt = getattr(torch_npu, "get_npu_format", None)
        if get_fmt is not None and int(get_fmt(t)) != 2:
            t = torch_npu.npu_format_cast(t, 2)
    return t


@register_op("glm_lightning_indexer_catlass", "npu")
def lightning_indexer_catlass_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, None]:
    """Select causal top-k with upstream ``flashinfer.glm_v5.lightning_indexer`` on Ascend."""
    ensure_catlass_cache_dir()
    import flashinfer

    q_bf16 = _as_npu_nd(query.to(torch.bfloat16))
    k_bf16 = _as_npu_nd(key.to(torch.bfloat16))
    w_bf16 = _as_npu_nd(weights.to(torch.bfloat16))
    indices, _ = flashinfer.glm_v5.lightning_indexer(
        q_bf16,
        k_bf16,
        w_bf16,
        actual_seq_lengths_query=None,
        actual_seq_lengths_key=None,
        layout="BSND",
        topk_length=topk,
        sparse_mode=1,
        return_value=False,
    )
    return indices.squeeze(2).to(torch.int32), None


def _pad_sparse_indices_2048(sparse_indices: torch.Tensor) -> torch.Tensor:
    """Pad trailing topK dimension to 2048 with -1 when sequence < 2048."""
    idx = sparse_indices.detach().to(torch.int32)
    k = idx.shape[-1]
    if k < 2048:
        idx = F.pad(idx, (0, 2048 - k), value=-1)
    return _as_npu_nd(idx)


class _CatlassSFAFunction(torch.autograd.Function):
    """BSND 16K MLA sparse attention via upstream ``flashinfer.glm_v5`` SFA/SFAG."""

    @staticmethod
    def forward(ctx, query, key, query_rope, key_rope, sparse_indices, scale):
        ensure_catlass_cache_dir()
        import flashinfer

        q_det = _as_npu_nd(query)
        k_det = _as_npu_nd(key)
        qr_det = _as_npu_nd(query_rope)
        kr_det = _as_npu_nd(key_rope)
        idx_det = _pad_sparse_indices_2048(sparse_indices)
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
        ctx.save_for_backward(q_det, k_det, qr_det, kr_det, idx_det, _as_npu_nd(out), _as_npu_nd(softmax_max), _as_npu_nd(softmax_sum))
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
            _as_npu_nd(d_out),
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
        q_c = query.detach().contiguous()
        k_c = key.detach().contiguous()
        qr_c = query_rope.detach().contiguous()
        kr_c = key_rope.detach().contiguous()
        idx_c = _pad_sparse_indices_2048(sparse_indices)
        out, softmax_max, softmax_sum, *_ = torch_npu.npu_sparse_flash_attention(
            q_c,
            k_c,
            k_c,
            sparse_indices=idx_c,
            block_table=None,
            actual_seq_lengths_query=None,
            actual_seq_lengths_kv=None,
            query_rope=qr_c,
            key_rope=kr_c,
            scale_value=float(scale),
            sparse_block_size=1,
            layout_query="BSND",
            layout_kv="BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(q_c, k_c, qr_c, kr_c, idx_c, out.detach(), softmax_max, softmax_sum)
        ctx.scale = float(scale)
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, d_out, _d_max, _d_sum):
        q_c, k_c, qr_c, kr_c, idx_c, out, softmax_max, softmax_sum = ctx.saved_tensors
        dq, dk, dv, dqr, dkr, *_ = torch_npu.npu_sparse_flash_attention_grad(
            q_c,
            k_c,
            k_c,
            idx_c,
            d_out.detach().contiguous(),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=qr_c,
            key_rope=kr_c,
            layout="BSND",
            sparse_mode=3,
            attention_mode=2,
        )
        return dq, dk + dv, dqr, dkr, None, None


@register_op("glm_sparse_flash_attention_catlass", "npu")
def sparse_flash_attention_catlass_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        query.ndim == 4
        and query.shape == (1, 16384, 64, 512)
        and key.shape == (1, 16384, 1, 512)
        and query.dtype == torch.bfloat16
    ):
        return _CatlassSFAFunction.apply(query, key, query_rope, key_rope, sparse_indices, scale)
    return _NpuSFABsndFunction.apply(query, key, query_rope, key_rope, sparse_indices, scale)


_SMLA_CSA_TOPK_LEN_CACHE: dict[tuple[torch.device, int, int, int], torch.Tensor] = {}


def _get_smla_csa_topk_len(device: torch.device, batch: int, seq: int, topk: int) -> torch.Tensor:
    key = (device, batch, seq, topk)
    buf = _SMLA_CSA_TOPK_LEN_CACHE.get(key)
    if buf is None:
        buf = torch.full((batch, seq, 1), topk, dtype=torch.int32, device=device)
        _SMLA_CSA_TOPK_LEN_CACHE[key] = buf
    return buf


class _FlashInferSMLACSAFunction(torch.autograd.Function):
    """BSND 16K dual-bank SMLA via upstream ``flashinfer.glm_v5`` SMLA CSA/Grad."""

    @staticmethod
    def forward(ctx, query, ori_kv, cmp_kv, indices, qr, ori_r, cmp_r, scale, cmp_ratio):
        import flashinfer

        q_d = _as_npu_nd(query)
        ori_d = _as_npu_nd(ori_kv)
        cmp_d = _as_npu_nd(cmp_kv)
        qr_d = _as_npu_nd(qr)
        ori_r_d = _as_npu_nd(ori_r)
        cmp_r_d = _as_npu_nd(cmp_r)
        idx_d = _as_npu_nd(indices)
        batch, seq = q_d.shape[0], q_d.shape[1]
        topk = idx_d.shape[-1]
        topk_len = _as_npu_nd(_get_smla_csa_topk_len(q_d.device, batch, seq, topk))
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
        ctx.save_for_backward(q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, _as_npu_nd(out), _as_npu_nd(lse))
        ctx.scale = float(scale)
        ctx.cmp_ratio = int(cmp_ratio)
        return out

    @staticmethod
    def backward(ctx, d_out):
        import flashinfer

        q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, out, lse = ctx.saved_tensors
        grads = flashinfer.glm_v5.sparse_flash_mla_grad(
            q_d,
            _as_npu_nd(d_out),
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


@register_op("glm_sparse_flash_mla_catlass", "npu")
def sparse_flash_mla_catlass_npu(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    cmp_ratio: int = 1,
) -> torch.Tensor:
    ensure_catlass_cache_dir()
    idx_det = _pad_sparse_indices_2048(cmp_sparse_indices)
    ratio = int(cmp_ratio)
    if (
        ratio == 1
        and query.ndim == 4
        and query.shape[0] == 1
        and query.shape[1] == 16384
        and query.shape[2:] == (64, 512)
        and ori_kv.shape == (1, 16384, 1, 512)
        and cmp_kv.shape == (1, 16384, 1, 512)
        and query.dtype == torch.bfloat16
    ):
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

    raise NotImplementedError(
        "glm_sparse_flash_mla_catlass on NPU via flashinfer.glm_v5 currently requires "
        f"bf16 shape (1, 16384, 64, 512) / kv (1, 16384, 1, 512) and cmp_ratio=1; "
        f"got query={tuple(query.shape)} ({query.dtype}), ori_kv={tuple(ori_kv.shape)}, "
        f"cmp_kv={tuple(cmp_kv.shape)}, cmp_ratio={ratio}."
    )


@register_op("glm_lightning_indexer_tnd", "npu")
def lightning_indexer_tnd_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select document-local causal top-k with native TorchNPU TND LightningIndexer (sparse_mode=3)."""
    indices, scores = torch_npu.npu_lightning_indexer(
        query.contiguous().to(torch.bfloat16),
        key.contiguous().to(torch.bfloat16),
        weights.contiguous().to(torch.bfloat16),
        actual_seq_lengths_query=actual_seq_lengths_query.to(device=query.device, dtype=torch.int32).contiguous(),
        actual_seq_lengths_key=actual_seq_lengths_key.to(device=query.device, dtype=torch.int32).contiguous(),
        layout_query="TND",
        layout_key="TND",
        sparse_count=topk,
        sparse_mode=3,
        return_value=True,
    )
    return indices.squeeze(1).to(torch.int32), scores.squeeze(1)


class _NpuSFATndFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, query_rope, key_rope, sparse_indices, scale, actual_seq_qlen, actual_seq_kvlen):
        q_c = query.contiguous()
        k_c = key.contiguous()
        qr_c = query_rope.contiguous()
        kr_c = key_rope.contiguous()
        idx_c = _pad_sparse_indices_2048(sparse_indices)
        aq = actual_seq_qlen.to(device=q_c.device, dtype=torch.int32).contiguous()
        ak = actual_seq_kvlen.to(device=q_c.device, dtype=torch.int32).contiguous()
        out, softmax_max, softmax_sum, *_ = torch_npu.npu_sparse_flash_attention(
            q_c,
            k_c,
            k_c,
            sparse_indices=idx_c,
            block_table=None,
            actual_seq_lengths_query=aq,
            actual_seq_lengths_kv=ak,
            query_rope=qr_c,
            key_rope=kr_c,
            scale_value=float(scale),
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(q_c, k_c, qr_c, kr_c, idx_c, out.detach(), softmax_max, softmax_sum, aq, ak)
        ctx.scale = float(scale)
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, d_out, _d_max, _d_sum):
        q_c, k_c, qr_c, kr_c, idx_c, out, softmax_max, softmax_sum, aq, ak = ctx.saved_tensors
        dq, dk, dv, dqr, dkr, *_ = torch_npu.npu_sparse_flash_attention_grad(
            q_c,
            k_c,
            k_c,
            idx_c,
            d_out.contiguous(),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=qr_c,
            key_rope=kr_c,
            actual_seq_qlen=aq,
            actual_seq_kvlen=ak,
            layout="TND",
            sparse_mode=3,
            attention_mode=2,
        )
        return dq, dk + dv, dqr, dkr, None, None, None, None


@register_op("glm_sparse_flash_attention_tnd", "npu")
def sparse_flash_attention_tnd_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _NpuSFATndFunction.apply(
        query, key, query_rope, key_rope, sparse_indices, float(scale), actual_seq_lengths_query, actual_seq_lengths_kv
    )


_SMLA_CSA_TND_TOPK_LEN_CACHE: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _get_smla_csa_tnd_topk_len(device: torch.device, rows: int, topk: int) -> torch.Tensor:
    key = (device, rows, topk)
    buf = _SMLA_CSA_TND_TOPK_LEN_CACHE.get(key)
    if buf is None:
        buf = torch.full((rows, 1), topk, dtype=torch.int32, device=device)
        _SMLA_CSA_TND_TOPK_LEN_CACHE[key] = buf
    return buf


class _FlashInferSMLATNDHybridFunction(torch.autograd.Function):
    """Fast TND SMLA: varlen ``flashinfer.glm_v5.sparse_flash_mla_csa`` fwd + per-doc ``sparse_flash_mla_grad`` bwd."""

    @staticmethod
    def forward(ctx, query, ori_kv, cmp_kv, indices, qr, ori_r, cmp_r, scale, cu_q, cu_ori, cu_cmp):
        import flashinfer

        q_d = _as_npu_nd(query)
        ori_d = _as_npu_nd(ori_kv)
        cmp_d = _as_npu_nd(cmp_kv)
        qr_d = _as_npu_nd(qr)
        ori_r_d = _as_npu_nd(ori_r)
        cmp_r_d = _as_npu_nd(cmp_r)
        idx_d = _as_npu_nd(indices)
        rows = q_d.shape[0]
        topk = idx_d.shape[-1]
        topk_len = _as_npu_nd(_get_smla_csa_tnd_topk_len(q_d.device, rows, topk))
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
            cu_seqlens_q=_as_npu_nd(cu_q),
            cu_seqlens_ori_kv=_as_npu_nd(cu_ori),
            cu_seqlens_cmp_kv=_as_npu_nd(cu_cmp),
        )
        ctx.save_for_backward(q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, _as_npu_nd(out), _as_npu_nd(lse))
        ctx.scale = float(scale)
        ctx.cu_q_list = cu_q.tolist()
        ctx.cu_ori_list = cu_ori.tolist()
        ctx.cu_cmp_list = cu_cmp.tolist()
        return out

    @staticmethod
    def backward(ctx, d_out):
        import flashinfer

        q_d, ori_d, cmp_d, idx_d, qr_d, ori_r_d, cmp_r_d, out, lse = ctx.saved_tensors
        dout_d = _as_npu_nd(d_out)
        dq = torch.empty_like(q_d)
        dori = torch.empty_like(ori_d)
        dcmp = torch.empty_like(cmp_d)
        dqr = torch.empty_like(qr_d)
        dorir = torch.empty_like(ori_r_d)
        dcmpr = torch.empty_like(cmp_r_d)
        topk = idx_d.shape[-1]
        for d in range(len(ctx.cu_q_list) - 1):
            qs, qe = ctx.cu_q_list[d], ctx.cu_q_list[d + 1]
            os_, oe = ctx.cu_ori_list[d], ctx.cu_ori_list[d + 1]
            cs, ce = ctx.cu_cmp_list[d], ctx.cu_cmp_list[d + 1]
            lc = ce - cs
            cmp_seg = cmp_d[cs:ce].unsqueeze(0)
            cmpr_seg = cmp_r_d[cs:ce].unsqueeze(0)
            # Pad short cmp_kv (< 2048) on the right with zeros so sparse_flash_mla_grad hits the fused
            # CATLASS kernel instead of the slow boundary fallback (selected indices remain strictly < lc).
            pad_c = max(0, topk - lc)
            if pad_c:
                cmp_seg = F.pad(cmp_seg, (0, 0, 0, 0, 0, pad_c))
                cmpr_seg = F.pad(cmpr_seg, (0, 0, 0, 0, 0, pad_c))
            grads = flashinfer.glm_v5.sparse_flash_mla_grad(
                _as_npu_nd(q_d[qs:qe].unsqueeze(0)),
                _as_npu_nd(dout_d[qs:qe].unsqueeze(0)),
                _as_npu_nd(out[qs:qe].unsqueeze(0)),
                _as_npu_nd(lse[:, qs:qe].unsqueeze(0)),
                _as_npu_nd(ori_d[os_:oe].unsqueeze(0)),
                _as_npu_nd(cmp_seg),
                _as_npu_nd(idx_d[qs:qe].unsqueeze(0)),
                ctx.scale,
                1,
                query_rope=_as_npu_nd(qr_d[qs:qe].unsqueeze(0)),
                ori_key_rope=_as_npu_nd(ori_r_d[os_:oe].unsqueeze(0)),
                cmp_key_rope=_as_npu_nd(cmpr_seg),
            )
            dq[qs:qe] = grads[0][0]
            dori[os_:oe] = grads[1][0]
            dcmp[cs:ce] = grads[2][0, :lc]
            dqr[qs:qe] = grads[6][0]
            dorir[os_:oe] = grads[7][0]
            dcmpr[cs:ce] = grads[8][0, :lc]
        return dq, dori, dcmp, None, dqr, dorir, dcmpr, None, None, None, None


@register_op("glm_sparse_flash_mla_tnd", "npu")
def sparse_flash_mla_tnd_npu(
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
    ensure_catlass_cache_dir()
    idx_det = _pad_sparse_indices_2048(cmp_sparse_indices)
    cu_q = cu_seqlens_q.to(device=query.device, dtype=torch.int32).contiguous()
    cu_ori = cu_seqlens_ori_kv.to(device=query.device, dtype=torch.int32).contiguous()
    cu_cmp = cu_seqlens_cmp_kv.to(device=query.device, dtype=torch.int32).contiguous()
    ratio = int(cmp_ratio)
    if (
        not torch.are_deterministic_algorithms_enabled()
        and ratio == 1
        and int(ori_win_left) == 127
        and int(ori_win_right) == 0
        and query.ndim == 3
        and query.shape[1:] == (64, 512)
        and ori_kv.ndim == 3
        and ori_kv.shape[1:] == (1, 512)
        and cmp_kv.ndim == 3
        and cmp_kv.shape[1:] == (1, 512)
        and query.dtype == torch.bfloat16
    ):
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

    raise NotImplementedError(
        "glm_sparse_flash_mla_tnd on NPU via flashinfer.glm_v5 currently requires "
        "non-deterministic mode, bf16 (T, 64, 512) / kv (T, 1, 512), cmp_ratio=1, "
        f"ori_win=(127, 0); got query={tuple(query.shape)} ({query.dtype}), "
        f"cmp_ratio={ratio}, ori_win=({int(ori_win_left)}, {int(ori_win_right)}), "
        f"deterministic={torch.are_deterministic_algorithms_enabled()}."
    )


class _IndexerKLTnd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        query_index,
        key_index,
        weights,
        indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        actual_seq_qlen,
        actual_seq_klen,
        query_mask,
    ):
        slig_indices = indices
        q_mask = None
        if query_mask is not None:
            q_mask = query_mask.to(device=indices.device, dtype=torch.bool)
            slig_indices = indices.masked_fill(~q_mask.unsqueeze(-1), -1)
        aq = actual_seq_qlen.tolist() if isinstance(actual_seq_qlen, torch.Tensor) else list(actual_seq_qlen)
        ak = actual_seq_klen.tolist() if isinstance(actual_seq_klen, torch.Tensor) else list(actual_seq_klen)
        grad_query, grad_key, grad_weights, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query.contiguous(),
            key.contiguous(),
            query_index.contiguous(),
            key_index.contiguous(),
            weights.contiguous(),
            slig_indices.unsqueeze(1).contiguous().to(torch.int32),
            maximum.contiguous(),
            total.contiguous(),
            scale_value=float(scale),
            query_rope=query_rope.contiguous(),
            key_rope=key_rope.contiguous(),
            actual_seq_qlen=aq,
            actual_seq_klen=ak,
            layout="TND",
            sparse_mode=3,
            pre_tokens=1048576,
            next_tokens=0,
        )
        if q_mask is not None:
            grad_query = grad_query * q_mask[:, None, None].to(grad_query.dtype)
            grad_weights = grad_weights * q_mask[:, None].to(grad_weights.dtype)
        ctx.save_for_backward(grad_query, grad_key, grad_weights)
        return loss[0] if isinstance(loss, (list, tuple)) else loss

    @staticmethod
    def backward(ctx, loss_gradient):
        gradients = tuple(value * loss_gradient for value in ctx.saved_tensors)
        return (None, None, *gradients, None, None, None, None, None, None, None, None, None)


@register_op("glm_indexer_kl_loss_tnd", "npu")
def indexer_kl_loss_tnd_npu(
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
    """Normalize fused TND Indexer KL by global ``total_tokens`` (padding topK to 1024-aligned tile)."""
    topk = indices.shape[-1]
    if total_tokens is not None:
        denom = int(total_tokens)
    elif query_mask is not None:
        denom = int(query_mask.to(dtype=torch.bool).sum().item())
    else:
        denom = int(query.shape[0])
    if topk <= 0 or topk > 8192 or query.shape[1] not in (32, 48, 64, 96, 128):
        return indexer_kl_loss_tnd_cpu(
            query,
            key,
            query_index,
            key_index,
            weights,
            indices,
            maximum,
            total,
            scale,
            query_rope,
            key_rope,
            actual_seq_qlen,
            actual_seq_klen,
            denom,
            query_mask=query_mask,
        )
    if query_mask is not None:
        q_mask = query_mask.to(device=query.device, dtype=torch.bool)
        n_valid = int(q_mask.sum().item())
        if n_valid == 0:
            return (query_index.sum() * 0.0 + key_index.sum() * 0.0 + weights.sum() * 0.0).to(torch.float32)
        if n_valid < int(q_mask.numel()) and bool(q_mask[:n_valid].all().item()):
            aq_list = actual_seq_qlen.tolist() if isinstance(actual_seq_qlen, torch.Tensor) else list(actual_seq_qlen)
            ak_list = actual_seq_klen.tolist() if isinstance(actual_seq_klen, torch.Tensor) else list(actual_seq_klen)
            if n_valid in aq_list:
                cut = aq_list.index(n_valid)
                aq_trim = aq_list[: cut + 1]
                ak_trim = ak_list[: cut + 1]
                k_valid = int(ak_trim[-1])
                pad = (-topk) % 1024
                idx_trim = indices[:n_valid]
                padded_indices = F.pad(idx_trim, (0, pad), value=-1) if pad else idx_trim
                # Slice maximum/total along the T dimension (NPU TND SFA returns [1, T, H] or [T, H, 1]).
                t_dim_max = 1 if maximum.ndim >= 2 and maximum.shape[1] == query.shape[0] else 0
                t_dim_tot = 1 if total.ndim >= 2 and total.shape[1] == query.shape[0] else 0
                max_trim = maximum.narrow(t_dim_max, 0, n_valid).contiguous()
                tot_trim = total.narrow(t_dim_tot, 0, n_valid).contiguous()
                loss = _IndexerKLTnd.apply(
                    query[:n_valid],
                    key[:k_valid],
                    query_index[:n_valid],
                    key_index[:k_valid],
                    weights[:n_valid],
                    padded_indices,
                    max_trim,
                    tot_trim,
                    scale,
                    query_rope[:n_valid],
                    key_rope[:k_valid],
                    aq_trim,
                    ak_trim,
                    None,
                )
                return loss / max(1, denom)
    pad = (-topk) % 1024
    padded_indices = F.pad(indices, (0, pad), value=-1) if pad else indices
    loss = _IndexerKLTnd.apply(
        query,
        key,
        query_index,
        key_index,
        weights,
        padded_indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        actual_seq_qlen,
        actual_seq_klen,
        query_mask,
    )
    return loss / max(1, denom)
