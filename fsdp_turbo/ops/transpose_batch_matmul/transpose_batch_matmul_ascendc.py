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

"""Batched matrix multiplication with token-major inputs and outputs."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable
from torch_npu import npu_transpose_batchmatmul

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.device import set_accelerator_compatible

from .transpose_batch_matmul_eager import transpose_batch_matmul_eager


@cache
def _ascend_platform(device):
    if not hasattr(torch.accelerator, "get_device_name"):
        set_accelerator_compatible()
    name = torch.accelerator.get_device_name(device)
    if name.startswith("Ascend950"):
        return "a5"
    if name.startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        return "a2a3"
    return None


def _project(x, weight, transpose, platform):
    if platform == "a2a3":
        # With perm_x1=[1, 0, 2], B*K and N must each fit below 65536. K changes for dX.
        if x.size(1) * x.size(2) >= 65536 or weight.size(1 if transpose else 2) >= 65536:
            return transpose_batch_matmul_eager(x, weight, transpose)
        if transpose:
            weight = weight.transpose(1, 2)
            transpose = False

    return npu_transpose_batchmatmul(
        x.contiguous(),
        weight,
        perm_x1=[1, 0, 2],
        perm_x2=[0, 2, 1] if transpose else [0, 1, 2],
        perm_y=[1, 0, 2],
    )


class _TransposeBatchMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, transpose, platform):
        ctx.save_for_backward(x, weight)
        ctx.transpose = transpose
        ctx.platform = platform
        return _project(x, weight, transpose, platform)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = _project(grad, weight, not ctx.transpose, ctx.platform) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            # The weight gradient needs a [1, 2, 0] permutation unsupported by the fused GEMM.
            left, right = (grad, x) if ctx.transpose else (x, grad)
            dw = torch.einsum("tnh,tnd->nhd", left, right)
        return dx, dw, None, None


@register_op("transpose_batch_matmul", "ascendc", devices=("npu",))
def transpose_batch_matmul_ascendc(x: torch.Tensor, weight: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Fuse the head and sequence permutations into forward and input-gradient GEMMs."""
    is_bf16_batch = x.dtype == weight.dtype == torch.bfloat16 and x.ndim == weight.ndim == 3
    if (
        is_bf16_batch
        and x.numel() > 0
        and x.size(1) == weight.size(0)
        and x.size(2) == weight.size(2 if transpose else 1)
        and all(size > 0 and size % 16 == 0 for size in weight.shape[1:])
    ):
        platform = _ascend_platform(x.device)
        if platform is not None:
            return _TransposeBatchMatmul.apply(x, weight, transpose, platform)
    return transpose_batch_matmul_eager(x, weight, transpose)
