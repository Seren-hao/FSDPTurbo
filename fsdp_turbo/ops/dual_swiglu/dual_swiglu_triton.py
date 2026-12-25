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

"""Triton NPU implementation for dual_swiglu."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .dual_swiglu_eager import dual_swiglu_eager


@triton.jit
def _dual_swiglu_fwd(G_ptr, U_ptr, O_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    g = tl.load(G_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(O_ptr + off, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _dual_swiglu_bwd(dO_ptr, G_ptr, U_ptr, dG_ptr, dU_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    do = tl.load(dO_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(dU_ptr + off, (do * g * sig).to(tl.bfloat16), mask=mask)
    tl.store(dG_ptr + off, (do * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=mask)


class _DualSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gate = gate.contiguous()
        up = up.contiguous()
        M = gate.numel() // gate.shape[-1]
        N = gate.shape[-1]
        out = torch.empty_like(gate)
        BM, BN = 32, 256
        _dual_swiglu_fwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            gate,
            up,
            out,
            M,
            N=N,
            BM=BM,
            BN=BN,
        )
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        M = gate.numel() // gate.shape[-1]
        N = gate.shape[-1]
        dg = torch.empty_like(gate)
        du = torch.empty_like(up)
        BM, BN = 32, 256
        _dual_swiglu_bwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            grad_out,
            gate,
            up,
            dg,
            du,
            M,
            N=N,
            BM=BM,
            BN=BN,
        )
        return dg, du


@register_op("dual_swiglu", "triton", devices=("npu",))
def dual_swiglu_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute BF16 dual-input SwiGLU via Triton on NPU, falling back to eager otherwise."""
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16 or gate.numel() == 0:
        return dual_swiglu_eager(gate, up)
    return _DualSwiGLU.apply(gate, up)
