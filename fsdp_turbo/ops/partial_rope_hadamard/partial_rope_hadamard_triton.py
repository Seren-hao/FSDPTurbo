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

"""Triton NPU implementation for partial_rope_hadamard."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .partial_rope_hadamard_eager import _hadamard_matrix, partial_rope_hadamard_eager


@triton.jit
def _idx_rope_hadamard_fwd_kernel(
    X_i32_ptr,
    X_ptr,
    Cos_ptr,
    Sin_ptr,
    H_ptr,
    Y_ptr,
    S,
    N_HEADS: tl.constexpr,
    stride_cs,
    stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    chunk = (S + npg - 1) // npg
    s0 = pid * chunk
    s1 = tl.minimum(s0 + chunk, S)
    rd = tl.arange(0, 128)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    h0 = tl.load(H_ptr + r32[:, None] * 128 + rd[None, :])
    h1 = tl.load(H_ptr + (32 + r32[:, None]) * 128 + rd[None, :])
    h2 = tl.load(H_ptr + (64 + r64[:, None]) * 128 + rd[None, :])
    rh = tl.arange(0, N_HEADS)
    for s in range(s0, s1):
        c = tl.load(Cos_ptr + s * stride_cs + r32).to(tl.float32)
        sn = tl.load(Sin_ptr + s * stride_ss + r32).to(tl.float32)
        base_i32 = (s * N_HEADS + rh[:, None]) * 64 + r32[None, :]
        pair = tl.load(X_i32_ptr + base_i32)
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        ye = (xe * c[None, :] - xo * sn[None, :]).to(tl.bfloat16).to(tl.float32)
        yo = (xo * c[None, :] + xe * sn[None, :]).to(tl.bfloat16).to(tl.float32)
        base = (s * N_HEADS + rh[:, None]) * 128
        xn = tl.load(X_ptr + base + (64 + r64[None, :])).to(tl.float32)
        out = tl.dot(ye, h0) + tl.dot(yo, h1) + tl.dot(xn, h2)
        tl.store(Y_ptr + base + rd[None, :], out.to(tl.bfloat16))


@triton.jit
def _idx_rope_hadamard_bwd_kernel(
    GY_ptr,
    Cos_ptr,
    Sin_ptr,
    H_ptr,
    DX_ptr,
    S,
    N_HEADS: tl.constexpr,
    stride_cs,
    stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    chunk = (S + npg - 1) // npg
    s0 = pid * chunk
    s1 = tl.minimum(s0 + chunk, S)
    rd = tl.arange(0, 128)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    h0 = tl.load(H_ptr + rd[:, None] * 128 + r32[None, :])
    h1 = tl.load(H_ptr + rd[:, None] * 128 + (32 + r32[None, :]))
    h2 = tl.load(H_ptr + rd[:, None] * 128 + (64 + r64[None, :]))
    rh = tl.arange(0, N_HEADS)
    for s in range(s0, s1):
        c = tl.load(Cos_ptr + s * stride_cs + r32).to(tl.float32)
        sn = tl.load(Sin_ptr + s * stride_ss + r32).to(tl.float32)
        base = (s * N_HEADS + rh[:, None]) * 128
        gy = tl.load(GY_ptr + base + rd[None, :]).to(tl.float32)
        g_ye = tl.dot(gy, h0).to(tl.bfloat16).to(tl.float32)
        g_yo = tl.dot(gy, h1).to(tl.bfloat16).to(tl.float32)
        g_n = tl.dot(gy, h2).to(tl.bfloat16)
        g_xe = (g_ye * c[None, :] + g_yo * sn[None, :]).to(tl.bfloat16)
        g_xo = (g_yo * c[None, :] - g_ye * sn[None, :]).to(tl.bfloat16)
        tl.store(DX_ptr + base + (r32[None, :] * 2), g_xe)
        tl.store(DX_ptr + base + (r32[None, :] * 2 + 1), g_xo)
        tl.store(DX_ptr + base + (64 + r64[None, :]), g_n)


class _FusedIdxRopeHadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        x_c = x.contiguous()
        c_c = cos_half if cos_half.stride(-1) == 1 else cos_half.contiguous()
        s_c = sin_half if sin_half.stride(-1) == 1 else sin_half.contiguous()
        _, S_len, H_cnt, _ = x_c.shape
        h_mat = _hadamard_matrix(128, x_c.device)
        y = torch.empty_like(x_c)
        _idx_rope_hadamard_fwd_kernel[(64,)](
            x_c.view(torch.int32),
            x_c,
            c_c,
            s_c,
            h_mat,
            y,
            S_len,
            N_HEADS=H_cnt,
            stride_cs=c_c.stride(0),
            stride_ss=s_c.stride(0),
        )
        ctx.save_for_backward(c_c, s_c)
        ctx.H_cnt = H_cnt
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        c_c, s_c = ctx.saved_tensors
        gy_c = gy.to(torch.bfloat16).contiguous()
        S_len = gy_c.shape[1]
        h_mat = _hadamard_matrix(128, gy_c.device)
        dx = torch.empty_like(gy_c)
        _idx_rope_hadamard_bwd_kernel[(64,)](
            gy_c,
            c_c,
            s_c,
            h_mat,
            dx,
            S_len,
            N_HEADS=ctx.H_cnt,
            stride_cs=c_c.stride(0),
            stride_ss=s_c.stride(0),
        )
        return dx, None, None


def _is_supported_partial_rope_hadamard(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> bool:
    if hidden_states.ndim != 4 or hidden_states.dtype != torch.bfloat16:
        return False
    batch, seq_len, heads, head_dim = hidden_states.shape
    if batch != 1 or seq_len <= 0 or (heads, head_dim) != (32, 128):
        return False
    cos_ok = cos_half.ndim == 2 and cos_half.shape[0] >= seq_len and cos_half.shape[-1] == 32
    sin_ok = sin_half.ndim == 2 and sin_half.shape[0] >= seq_len and sin_half.shape[-1] == 32
    return cos_ok and sin_ok


@register_op("partial_rope_hadamard", "triton", devices=("npu",))
def partial_rope_hadamard_triton(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Run fused leading partial RoPE + Hadamard128 via Triton on BF16 ``[1, S, 32, 128]`` tensors."""
    if _is_supported_partial_rope_hadamard(hidden_states, cos_half, sin_half):
        return _FusedIdxRopeHadamard.apply(hidden_states, cos_half, sin_half)
    return partial_rope_hadamard_eager(hidden_states, cos_half, sin_half)
