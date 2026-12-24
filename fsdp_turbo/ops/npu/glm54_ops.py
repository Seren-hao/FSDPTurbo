# Copyright 2026 Huawei Technologies Co., Ltd.
"""GLM54 dedicated Triton fused operator (SplitPartialRoPE)."""

import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Fused Split + Interleaved Partial RoPE for Glm54Attention Q [1, S, 64, 256]
# ==============================================================================
@triton.jit
def _split_rope_i32_pers_fwd(
    Q_ptr, Q_i32_ptr, Cos_ptr, Sin_ptr, Qn_ptr, Qr_i32_ptr,
    S, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    for s in range(pid, S, npg):
        base_in = (s * 64 + hs[:, None]) * 256
        base_nope = (s * 64 + hs[:, None]) * 192
        x0 = tl.load(Q_ptr + base_in + c128[None, :])
        tl.store(Qn_ptr + base_nope + c128[None, :], x0)
        x1 = tl.load(Q_ptr + base_in + 128 + c64[None, :])
        tl.store(Qn_ptr + base_nope + 128 + c64[None, :], x1)

        pair = tl.load(Q_i32_ptr + (s * 64 + hs[:, None]) * 128 + 96 + c32[None, :])
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        ye = xe * cos - xo * sin
        yo = xo * cos + xe * sin
        ye_i32 = (ye.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        yo_i32 = (yo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(Qr_i32_ptr + (s * 64 + hs[:, None]) * 32 + c32[None, :], ye_i32 | yo_i32)


@triton.jit
def _split_rope_i32_pers_bwd(
    dQn_ptr, dQr_i32_ptr, Cos_ptr, Sin_ptr, dQ_ptr, dQ_i32_ptr,
    S, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    for s in range(pid, S, npg):
        base_out = (s * 64 + hs[:, None]) * 256
        base_nope = (s * 64 + hs[:, None]) * 192
        dn0 = tl.load(dQn_ptr + base_nope + c128[None, :])
        tl.store(dQ_ptr + base_out + c128[None, :], dn0)
        dn1 = tl.load(dQn_ptr + base_nope + 128 + c64[None, :])
        tl.store(dQ_ptr + base_out + 128 + c64[None, :], dn1)

        pair = tl.load(dQr_i32_ptr + (s * 64 + hs[:, None]) * 32 + c32[None, :])
        dye = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        dyo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        dxe = dye * cos + dyo * sin
        dxo = dyo * cos - dye * sin
        dxe_i32 = (dxe.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        dxo_i32 = (dxo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(dQ_i32_ptr + (s * 64 + hs[:, None]) * 128 + 96 + c32[None, :], dxe_i32 | dxo_i32)


class _SplitPartialRoPEBSND(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        q = q.contiguous()
        if cos_half.stride(-1) != 1:
            cos_half = cos_half.contiguous()
        if sin_half.stride(-1) != 1:
            sin_half = sin_half.contiguous()
        S = q.shape[1]
        qn = torch.empty((1, S, 64, 192), dtype=q.dtype, device=q.device)
        qr = torch.empty((1, S, 64, 64), dtype=q.dtype, device=q.device)
        _split_rope_i32_pers_fwd[(128,)](
            q, q.view(torch.int32), cos_half, sin_half, qn, qr.view(torch.int32),
            S, cos_half.stride(0), sin_half.stride(0),
        )
        ctx.save_for_backward(cos_half, sin_half)
        return qn, qr

    @staticmethod
    def backward(ctx, dqn: torch.Tensor, dqr: torch.Tensor):
        cos_half, sin_half = ctx.saved_tensors
        S = cos_half.shape[0]
        dqn_c = torch.zeros((1, S, 64, 192), dtype=dqr.dtype, device=dqr.device) if dqn is None else dqn.contiguous()
        dqr_c = torch.zeros((1, S, 64, 64), dtype=dqn_c.dtype, device=dqn_c.device) if dqr is None else dqr.contiguous()
        dq = torch.empty((1, S, 64, 256), dtype=dqn_c.dtype, device=dqn_c.device)
        _split_rope_i32_pers_bwd[(128,)](
            dqn_c, dqr_c.view(torch.int32), cos_half, sin_half, dq, dq.view(torch.int32),
            S, cos_half.stride(0), sin_half.stride(0),
        )
        return dq, None, None


def split_partial_rope_bsnd(q: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
    """Split [1, S, 64, 256] Q into contiguous (query_nope [1, S, 64, 192], rotated query_rope [1, S, 64, 64])."""
    return _SplitPartialRoPEBSND.apply(q, cos_half, sin_half)
