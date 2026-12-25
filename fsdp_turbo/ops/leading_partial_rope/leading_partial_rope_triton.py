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

"""Triton NPU implementation for leading_partial_rope."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .leading_partial_rope_eager import leading_partial_rope_eager


@triton.jit
def _idx_partial_rope_fwd_i32(
    X_ptr,
    X_i32_ptr,
    Cos_ptr,
    Sin_ptr,
    Out_ptr,
    S,
    H: tl.constexpr,
    stride_cs,
    stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, H)
    c32 = tl.arange(0, 32)
    c64 = tl.arange(0, 64)
    for s in range(pid, S, npg):
        base_i32 = (s * H + hs[:, None]) * 64 + c32[None, :]
        pair = tl.load(X_i32_ptr + base_i32)
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        ye = (xe * cos - xo * sin).to(tl.bfloat16)
        yo = (xo * cos + xe * sin).to(tl.bfloat16)
        base_out = (s * H + hs[:, None]) * 128
        tl.store(Out_ptr + base_out + c32[None, :], ye)
        tl.store(Out_ptr + base_out + 32 + c32[None, :], yo)
        nope = tl.load(X_ptr + base_out + 64 + c64[None, :])
        tl.store(Out_ptr + base_out + 64 + c64[None, :], nope)


@triton.jit
def _idx_partial_rope_bwd_i32(
    dOut_ptr,
    Cos_ptr,
    Sin_ptr,
    dX_ptr,
    dX_i32_ptr,
    S,
    H: tl.constexpr,
    stride_cs,
    stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, H)
    c32 = tl.arange(0, 32)
    c64 = tl.arange(0, 64)
    for s in range(pid, S, npg):
        base_out = (s * H + hs[:, None]) * 128
        dye = tl.load(dOut_ptr + base_out + c32[None, :]).to(tl.float32)
        dyo = tl.load(dOut_ptr + base_out + 32 + c32[None, :]).to(tl.float32)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        dxe = dye * cos + dyo * sin
        dxo = dyo * cos - dye * sin
        dxe_i32 = (dxe.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        dxo_i32 = (dxo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(dX_i32_ptr + (s * H + hs[:, None]) * 64 + c32[None, :], dxe_i32 | dxo_i32)
        dnope = tl.load(dOut_ptr + base_out + 64 + c64[None, :]).to(tl.bfloat16)
        tl.store(dX_ptr + base_out + 64 + c64[None, :], dnope)


class _IdxPartialRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        x = x.contiguous()
        if cos_half.stride(-1) != 1:
            cos_half = cos_half.contiguous()
        if sin_half.stride(-1) != 1:
            sin_half = sin_half.contiguous()
        _, S, H, _ = x.shape
        out = torch.empty_like(x)
        npg = 128 if H >= 8 else 64
        _idx_partial_rope_fwd_i32[(npg,)](
            x,
            x.view(torch.int32),
            cos_half,
            sin_half,
            out,
            S,
            H,
            cos_half.stride(0),
            sin_half.stride(0),
        )
        ctx.save_for_backward(cos_half, sin_half)
        ctx.H = H
        ctx.seq_len = S
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        cos_half, sin_half = ctx.saved_tensors
        dout = dout.to(torch.bfloat16).contiguous()
        seq_len = ctx.seq_len
        dx = torch.empty_like(dout)
        npg = 128 if ctx.H >= 8 else 64
        _idx_partial_rope_bwd_i32[(npg,)](
            dout,
            cos_half,
            sin_half,
            dx,
            dx.view(torch.int32),
            seq_len,
            ctx.H,
            cos_half.stride(0),
            sin_half.stride(0),
        )
        return dx, None, None


def _is_supported_leading_partial_rope(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> bool:
    if hidden_states.ndim != 4 or hidden_states.dtype != torch.bfloat16:
        return False
    batch, seq_len, heads, head_dim = hidden_states.shape
    if batch != 1 or seq_len <= 0 or head_dim != 128:
        return False
    if heads <= 0 or (heads & (heads - 1)) != 0:
        return False
    cos_ok = cos_half.ndim == 2 and cos_half.shape[0] >= seq_len and cos_half.shape[-1] == 32
    sin_ok = sin_half.ndim == 2 and sin_half.shape[0] >= seq_len and sin_half.shape[-1] == 32
    return cos_ok and sin_ok


@register_op("leading_partial_rope", "triton", devices=("npu",))
def leading_partial_rope_triton(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Run fused leading partial RoPE via Triton on BF16 ``[1, S, H, 128]`` tensors."""
    if _is_supported_leading_partial_rope(hidden_states, cos_half, sin_half):
        return _IdxPartialRoPE.apply(hidden_states, cos_half, sin_half)
    return leading_partial_rope_eager(hidden_states, cos_half, sin_half)
