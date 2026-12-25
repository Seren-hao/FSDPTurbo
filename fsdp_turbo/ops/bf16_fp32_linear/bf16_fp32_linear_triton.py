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

"""Triton NPU implementation for bf16_fp32_linear."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .bf16_fp32_linear_eager import bf16_fp32_linear_eager


@triton.jit
def _fused_bf16_fp32_linear_fwd(
    X_ptr,
    W_ptr,
    Y_ptr,
    S,
    D: tl.constexpr,
    N_OUT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for m0 in range(pid * BM, S, npg * BM):
        rm = m0 + tl.arange(0, BM)
        acc = tl.zeros([BM, N_OUT], dtype=tl.float32)
        for k0 in range(0, D, BK):
            x_blk = tl.load(X_ptr + rm[:, None] * D + (k0 + rk[None, :])).to(tl.float32)
            w_blk = tl.load(W_ptr + rn[None, :] * D + (k0 + rk[:, None]))
            acc += tl.dot(x_blk, w_blk)
        tl.store(Y_ptr + rm[:, None] * N_OUT + rn[None, :], acc)


@triton.jit
def _fused_bf16_fp32_linear_bwd_dx(
    GY_ptr,
    W_ptr,
    DX_ptr,
    S,
    D: tl.constexpr,
    N_OUT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for m0 in range(pid * BM, S, npg * BM):
        rm = m0 + tl.arange(0, BM)
        gy_blk = tl.load(GY_ptr + rm[:, None] * N_OUT + rn[None, :])
        for k0 in range(0, D, BK):
            w_blk = tl.load(W_ptr + rn[:, None] * D + (k0 + rk[None, :]))
            dx_blk = tl.dot(gy_blk, w_blk)
            tl.store(DX_ptr + rm[:, None] * D + (k0 + rk[None, :]), dx_blk.to(tl.bfloat16))


@triton.jit
def _fused_bf16_fp32_linear_bwd_dw(
    GY_ptr,
    X_ptr,
    DW_ptr,
    S,
    D: tl.constexpr,
    N_OUT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    n_kblks = D // BK
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for kb in range(pid, n_kblks, npg):
        k0 = kb * BK
        acc = tl.zeros([N_OUT, BK], dtype=tl.float32)
        for m0 in range(0, S, BM):
            rm = m0 + tl.arange(0, BM)
            gy_t = tl.load(GY_ptr + rm[None, :] * N_OUT + rn[:, None])
            x_blk = tl.load(X_ptr + rm[:, None] * D + (k0 + rk[None, :])).to(tl.float32)
            acc += tl.dot(gy_t, x_blk)
        tl.store(DW_ptr + rn[:, None] * D + (k0 + rk[None, :]), acc)


class _FusedBF16ToFP32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        x_c = x.contiguous()
        w_c = w.contiguous()
        S_len, D_len = x_c.shape
        N_out = w_c.shape[0]
        y = torch.empty((S_len, N_out), dtype=torch.float32, device=x_c.device)
        _fused_bf16_fp32_linear_fwd[(64,)](x_c, w_c, y, S_len, D=D_len, N_OUT=N_out, BM=64, BK=256)
        ctx.save_for_backward(x_c, w_c)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        gy_c = gy.to(torch.float32).contiguous()
        S_len, D_len = x_c.shape
        N_out = w_c.shape[0]
        dx = torch.empty_like(x_c) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(w_c) if ctx.needs_input_grad[1] else None
        if dx is not None:
            _fused_bf16_fp32_linear_bwd_dx[(64,)](gy_c, w_c, dx, S_len, D=D_len, N_OUT=N_out, BM=64, BK=256)
        if dw is not None:
            _fused_bf16_fp32_linear_bwd_dw[(48,)](gy_c, x_c, dw, S_len, D=D_len, N_OUT=N_out, BM=128, BK=128)
        return dx, dw


def _is_supported_bf16_fp32_linear(inputs: torch.Tensor, weight: torch.Tensor) -> bool:
    if inputs.ndim != 2 or weight.ndim != 2 or inputs.shape[1] != weight.shape[1]:
        return False
    if inputs.dtype != torch.bfloat16 or weight.dtype != torch.float32:
        return False
    rows, hidden_dim = inputs.shape
    return rows > 0 and rows % 128 == 0 and hidden_dim % 256 == 0 and weight.shape[0] in (16, 32, 64)


@register_op("bf16_fp32_linear", "triton", devices=("npu",))
def bf16_fp32_linear_triton(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run fused BF16-to-FP32 linear via Triton on aligned shapes, falling back to eager otherwise."""
    if _is_supported_bf16_fp32_linear(inputs, weight):
        return _FusedBF16ToFP32Linear.apply(inputs, weight)
    return bf16_fp32_linear_eager(inputs, weight)
