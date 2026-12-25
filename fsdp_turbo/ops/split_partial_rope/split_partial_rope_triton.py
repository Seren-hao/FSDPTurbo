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

"""Triton NPU implementation for split_partial_rope."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op

from .split_partial_rope_eager import split_partial_rope_eager


@triton.jit
def _split_rope_i32_pers_fwd(
    Q_ptr,
    Q_i32_ptr,
    Cos_ptr,
    Sin_ptr,
    Qn_ptr,
    Qr_i32_ptr,
    S,
    stride_cs,
    stride_ss,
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
    dQn_ptr,
    dQr_i32_ptr,
    Cos_ptr,
    Sin_ptr,
    dQ_ptr,
    dQ_i32_ptr,
    S,
    stride_cs,
    stride_ss,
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
            q,
            q.view(torch.int32),
            cos_half,
            sin_half,
            qn,
            qr.view(torch.int32),
            S,
            cos_half.stride(0),
            sin_half.stride(0),
        )
        ctx.save_for_backward(cos_half, sin_half)
        ctx.seq_len = S
        return qn, qr

    @staticmethod
    def backward(ctx, dqn: torch.Tensor | None, dqr: torch.Tensor | None):
        if dqn is None and dqr is None:
            return None, None, None
        cos_half, sin_half = ctx.saved_tensors
        seq_len = ctx.seq_len
        device = cos_half.device
        dqn_c = (
            torch.zeros((1, seq_len, 64, 192), dtype=torch.bfloat16, device=device)
            if dqn is None
            else dqn.to(torch.bfloat16).contiguous()
        )
        dqr_c = (
            torch.zeros((1, seq_len, 64, 64), dtype=torch.bfloat16, device=device)
            if dqr is None
            else dqr.to(torch.bfloat16).contiguous()
        )
        dq = torch.empty((1, seq_len, 64, 256), dtype=torch.bfloat16, device=device)
        _split_rope_i32_pers_bwd[(128,)](
            dqn_c,
            dqr_c.view(torch.int32),
            cos_half,
            sin_half,
            dq,
            dq.view(torch.int32),
            seq_len,
            cos_half.stride(0),
            sin_half.stride(0),
        )
        return dq, None, None


def _is_supported_split_partial_rope(
    query: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> bool:
    if query.ndim != 4 or query.dtype != torch.bfloat16:
        return False
    batch, seq_len, heads, head_dim = query.shape
    if batch != 1 or seq_len <= 0 or (heads, head_dim) != (64, 256):
        return False
    cos_ok = cos_half.ndim == 2 and cos_half.shape[0] >= seq_len and cos_half.shape[-1] == 32
    sin_ok = sin_half.ndim == 2 and sin_half.shape[0] >= seq_len and sin_half.shape[-1] == 32
    return cos_ok and sin_ok


@register_op("split_partial_rope", "triton", devices=("npu",))
def split_partial_rope_triton(
    query: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused split + trailing interleaved RoPE on BF16 ``[1, S, 64, 256]`` queries."""
    if _is_supported_split_partial_rope(query, cos_half, sin_half):
        return _SplitPartialRoPEBSND.apply(query, cos_half, sin_half)
    return split_partial_rope_eager(query, cos_half, sin_half)
