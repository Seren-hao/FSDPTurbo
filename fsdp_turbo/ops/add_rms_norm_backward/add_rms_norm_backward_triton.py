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

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .add_rms_norm_backward_eager import add_rms_norm_backward_eager


@triton.jit
def _add_norm_grad(X, R, W, RSTD, DY, DS, DX, DW, rows, WIDTH: tl.constexpr, HAS_SUM: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    weight = tl.load(W + cols).to(tl.float32)
    dw = tl.zeros((WIDTH,), tl.float32)
    for row in range(pid, rows, tl.num_programs(0)):
        offsets = row * WIDTH + cols
        inv = tl.load(RSTD + row).to(tl.float32)
        x = tl.load(X + offsets).to(tl.float32)
        residual = tl.load(R + offsets).to(tl.float32)
        # Reconstruct the unrounded sum used by the fused forward.
        norm = (x + residual) * inv
        dy = tl.load(DY + offsets).to(tl.float32)
        dw += dy * norm
        weighted = dy * weight
        dot = tl.sum(weighted * norm, axis=0) / WIDTH
        dx = (weighted - norm * dot) * inv
        if HAS_SUM:
            dx += tl.load(DS + offsets).to(tl.float32)
        tl.store(DX + offsets, dx.to(tl.bfloat16))
    tl.store(DW + pid * WIDTH + cols, dw)


@triton.jit
def _reduce_dw(PARTIAL, DW, WIDTH: tl.constexpr):
    cols = tl.program_id(0) * 128 + tl.arange(0, 128)
    offsets = tl.arange(0, 64)[:, None] * WIDTH + cols[None, :]
    tl.store(DW + cols, tl.sum(tl.load(PARTIAL + offsets), axis=0).to(tl.bfloat16))


@register_op("add_rms_norm_backward", "triton", devices=("npu",))
def add_rms_norm_backward_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_output: torch.Tensor,
    grad_sum: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the shared input gradient and the RMSNorm weight gradient."""
    width = 6144
    rows = x.numel() // width
    if (
        torch.is_grad_enabled()
        or not rows
        or x.shape[-1] != width
        or weight.shape != (width,)
        or weight.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or residual.shape != x.shape
        or grad_output.shape != x.shape
        or (grad_sum is not None and grad_sum.shape != x.shape)
        or rstd.numel() != rows
        or x.numel() >= 2**31
    ):
        return add_rms_norm_backward_eager(x, residual, weight, rstd, grad_output, grad_sum)

    # Each program owns one partial weight gradient. Reduce in a fixed order without atomics.
    partial = torch.empty((64, width), dtype=torch.float32, device=x.device)
    dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    dw = torch.empty_like(weight)
    dy = grad_output.contiguous()
    ds = dy if grad_sum is None else grad_sum.contiguous()
    _add_norm_grad[(64,)](
        x.contiguous(), residual.contiguous(), weight.contiguous(), rstd.contiguous(),
        dy, ds, dx, partial, rows, width, grad_sum is not None,
    )
    _reduce_dw[(width // 128,)](partial, dw, width)
    return dx, dw
