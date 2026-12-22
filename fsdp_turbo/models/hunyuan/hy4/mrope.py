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
"""Triton-Ascend rotation over strided BSHD values with half-width coefficients."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.triton.utils import get_vector_num


@triton.jit
def _round_bf16(value):
    """Round to BF16 in a form the Triton-Ascend compiler cannot fold away."""
    rounded = tl.cast(value, tl.bfloat16, fp_downcast_rounding='rtne')
    bits = rounded.to(tl.int16, bitcast=True).to(tl.int32) << 16
    return bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=['num_tokens'])
def _mrope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_tokens,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    X_B: tl.constexpr,
    X_S: tl.constexpr,
    X_H: tl.constexpr,
    COS_B: tl.constexpr,
    COS_S: tl.constexpr,
    COS_D: tl.constexpr,
    SIN_B: tl.constexpr,
    SIN_S: tl.constexpr,
    SIN_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    token_lanes = tl.arange(0, BLOCK_T)
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, D)
    pairs = tl.arange(0, D // 2)
    start = tl.program_id(0) * BLOCK_T
    stride = tl.num_programs(0) * BLOCK_T
    for base in range(start, num_tokens, stride):
        tokens = base + token_lanes
        batch = tokens // S
        sequence = tokens % S
        valid = (tokens < num_tokens)[:, None, None] & (heads < H)[None, :, None]
        x_base = batch * X_B + sequence * X_S
        x_offsets = x_base[:, None, None] + heads[None, :, None] * X_H + dims[None, None, :]
        value = tl.load(x_ptr + x_offsets, valid, other=0).to(tl.float32)
        even, odd = tl.split(tl.reshape(value, (BLOCK_T, BLOCK_H, D // 2, 2)))
        cos_offsets = (batch * COS_B + sequence * COS_S)[:, None] + pairs[None, :] * COS_D
        sin_offsets = (batch * SIN_B + sequence * SIN_S)[:, None] + pairs[None, :] * SIN_D
        cos = tl.load(cos_ptr + cos_offsets, (tokens < num_tokens)[:, None], other=0).to(tl.float32)[:, None, :]
        sin = tl.load(sin_ptr + sin_offsets, (tokens < num_tokens)[:, None], other=0).to(tl.float32)[:, None, :]
        if BACKWARD:
            first = _round_bf16(even * cos) + _round_bf16(odd * sin)
            second = _round_bf16(odd * cos) - _round_bf16(even * sin)
        else:
            first = even * cos + (-odd) * sin
            second = odd * cos + even * sin
        rotated = tl.reshape(tl.join(first, second), (BLOCK_T, BLOCK_H, D))
        result = tl.cast(rotated, tl.bfloat16, fp_downcast_rounding='rtne')
        out_offsets = (tokens[:, None, None] * H + heads[None, :, None]) * D + dims[None, None, :]
        tl.store(out_ptr + out_offsets, result, valid)


def _supported(value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> bool:
    """Check the strided BF16 BSHD layout the kernel is written for."""
    return (
        value.device.type == 'npu'
        and value.dtype == torch.bfloat16
        and value.ndim == 4
        and value.numel() > 0
        and value.stride(-1) == 1
        and value.shape[-1] in (32, 64)
        and cosine.shape == sine.shape == (*value.shape[:2], 1, value.shape[-1] // 2)
        and cosine.dtype in (torch.bfloat16, torch.float32)
        and sine.dtype in (torch.bfloat16, torch.float32)
        and cosine.device == sine.device == value.device
        and not (cosine.requires_grad or sine.requires_grad)
    )


def _rotate(value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, *, backward: bool = False) -> torch.Tensor:
    """Rotate BSHD values, or build their gradient when ``backward`` is set."""
    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    num_tokens = value.shape[0] * value.shape[1]
    block_heads = triton.next_power_of_2(value.shape[2])
    block_tokens = max(1, 2048 // (block_heads * value.shape[3]))
    grid = (min(get_vector_num(), triton.cdiv(num_tokens, block_tokens)),)
    _mrope_kernel[grid](
        value,
        cosine,
        sine,
        output,
        num_tokens,
        *value.shape[1:],
        *value.stride()[:3],
        *cosine.stride()[:2],
        cosine.stride(-1),
        *sine.stride()[:2],
        sine.stride(-1),
        block_tokens,
        block_heads,
        backward,
        enable_fp_fusion=False,
    )
    return output


class _Rotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, cosine, sine):
        ctx.save_for_backward(cosine, sine)
        return _rotate(value, cosine, sine)

    @staticmethod
    def backward(ctx, grad_output):
        cosine, sine = ctx.saved_tensors
        grad = grad_output if grad_output.stride(-1) == 1 else grad_output.contiguous()
        return _rotate(grad, cosine, sine, backward=True), None, None


def rotate_pair(
    query: torch.Tensor, key: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Rotate Hy4's interleaved Q/K slices or defer to the native positional embedding."""
    cosine, sine = (x[..., : query.size(-1) // 2].unsqueeze(2) for x in (cosine, sine))
    if not (_supported(query, cosine, sine) and _supported(key, cosine, sine)):
        return None
    return _Rotation.apply(query, cosine, sine), _Rotation.apply(key, cosine, sine)
