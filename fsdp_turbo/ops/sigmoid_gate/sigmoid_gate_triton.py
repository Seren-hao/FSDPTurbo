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

"""Pointwise sigmoid gate with recomputed BF16 sigmoid in backward."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.triton.utils import get_vector_num

from .sigmoid_gate_eager import sigmoid_gate_eager


@triton.jit
def _rounded(value):
    # Preserve the intermediate BF16 rounding across compiler cast folding.
    rounded = tl.cast(value, tl.bfloat16, fp_downcast_rounding="rtne")
    bits = rounded.to(tl.int16, bitcast=True).to(tl.int32) << 16
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _sigmoid_gate(values, gate, output, grad, grad_gate, count, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, count, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        valid = offsets < count
        x = tl.load(values + offsets, valid, other=0).to(tl.float32)
        logits = tl.load(gate + offsets, valid, other=0).to(tl.float32)
        sigmoid = _rounded(tl.sigmoid(logits))
        if BACKWARD:
            dy = tl.load(grad + offsets, valid, other=0).to(tl.float32)
            dg = _rounded(dy * x) * (1.0 - sigmoid) * sigmoid
            tl.store(grad_gate + offsets, tl.cast(dg, tl.bfloat16, fp_downcast_rounding="rtne"), valid)
            result = dy * sigmoid
        else:
            result = x * sigmoid
        tl.store(output + offsets, tl.cast(result, tl.bfloat16, fp_downcast_rounding="rtne"), valid)


def _run(values, gate, grad=None):
    output = torch.empty_like(values)
    grad_gate = torch.empty_like(gate) if grad is not None else None
    block = 4096
    grid = (min(get_vector_num(), triton.cdiv(values.numel(), block)),)
    _sigmoid_gate[grid](
        values, gate, output, grad, grad_gate, values.numel(), block, grad is not None, enable_fp_fusion=False
    )
    return output, grad_gate


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, gate):
        ctx.save_for_backward(values, gate)
        return _run(values, gate)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        values, gate = ctx.saved_tensors
        return _run(values, gate, grad.contiguous())


@register_op("sigmoid_gate", "triton", devices=("npu",))
def sigmoid_gate_triton(values: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fuse sigmoid and multiplication on contiguous BF16 tensors."""
    if (
        values.dtype == gate.dtype == torch.bfloat16
        and values.shape == gate.shape
        and values.numel() > 0
        and values.is_contiguous()
        and gate.is_contiguous()
    ):
        return _Gate.apply(values, gate)
    return sigmoid_gate_eager(values, gate)
