# Copyright 2025 Huawei Technologies Co., Ltd.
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
# Copyright (c) 2021, OpenAI.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op

if TYPE_CHECKING:
    from torch.autograd.function import FunctionCtx


class _GroupedMatmulCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, m_split, weights):
        ctx.matmul_dtype = inputs.dtype
        ctx.group_list = [0] + torch.cumsum(m_split, dim=0).tolist()
        ctx.input_shape = inputs.shape
        ctx.weight_shape = weights.shape
        ctx.weight_dtype = weights.dtype
        ctx.save_for_backward(inputs if ctx.needs_input_grad[2] else None, weights if ctx.needs_input_grad[0] else None)
        output = torch.zeros((inputs.size(0), weights.size(1)), dtype=inputs.dtype, device=inputs.device)
        for group_index in range(len(ctx.group_list) - 1):
            start_index = ctx.group_list[group_index]
            end_index = ctx.group_list[group_index + 1]
            if start_index == end_index:
                continue
            group_output = torch.matmul(inputs[start_index:end_index], weights[group_index].transpose(0, 1))
            ctx.matmul_dtype = group_output.dtype
            output[start_index:end_index] = group_output
            del group_output
        return output

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weights = ctx.saved_tensors
        grad_inputs = grad_output.new_zeros(ctx.input_shape) if weights is not None else None
        grad_weights = grad_output.new_zeros(ctx.weight_shape, dtype=ctx.weight_dtype) if inputs is not None else None
        for group_index in range(len(ctx.group_list) - 1):
            start_index = ctx.group_list[group_index]
            end_index = ctx.group_list[group_index + 1]
            if start_index == end_index:
                continue
            group_grad_output = grad_output[start_index:end_index].to(ctx.matmul_dtype)
            if grad_inputs is not None:
                grad_inputs[start_index:end_index] = torch.matmul(
                    group_grad_output, weights[group_index].to(ctx.matmul_dtype)
                )
            if grad_weights is not None:
                grad_weights[group_index] = torch.matmul(
                    group_grad_output.transpose(0, 1), inputs[start_index:end_index].to(ctx.matmul_dtype)
                )
        return grad_inputs, None, grad_weights


@register_op('grouped_matmul', 'eager')
def grouped_matmul_eager(
    inputs: torch.Tensor, m_split: torch.Tensor, weights: torch.Tensor, weights_layout: str = "linear"
) -> torch.Tensor:
    """
    Grouped matrix multiplication.

    Weights follow the linear-layer convention: [num_groups, output_dim, input_dim]
    (i.e. [out_features, in_features] per expert). They are always transposed to
    [num_groups, input_dim, output_dim] before the matmul. This avoids the
    unreliable shape-based detection that breaks when input_dim == output_dim.
    ``weights_layout="input_major"`` accepts [num_groups, input_dim, output_dim]
    and transposes it to the linear convention first; the returned weight
    gradient keeps the caller's layout through autograd.

    Forward and first-order backward write into preallocated buffers without
    building per-expert CopySlices backward chains. Empty groups have zero
    weight gradients, and only requested input/weight gradients are allocated.

    Args:
        inputs: Tensor of shape [batch_size, input_dim]
        m_split: Tensor of group sizes that sum to batch_size
        weights: Weight tensor of shape [num_groups, output_dim, input_dim]
        weights_layout: "linear" (default) or "input_major"

    Returns:
        Tensor of shape [batch_size, output_dim]
    """
    if weights_layout == "input_major":
        weights = weights.transpose(1, 2)
    return _GroupedMatmulCPU.apply(inputs, m_split, weights)


def _grouped_mm(input_tensor: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    grouped_mm = getattr(F, 'grouped_mm', None)
    if grouped_mm is None:
        grouped_mm = getattr(torch, '_grouped_mm', None)
    if grouped_mm is None:
        raise RuntimeError('CUDA grouped matmul requires torch.nn.functional.grouped_mm or torch._grouped_mm.')
    return grouped_mm(input_tensor, mat_b, offs=offs)


class GroupedMatmulCUDA(torch.autograd.Function):
    """
    CUDA grouped matmul using the public API or its PyTorch 2.9 predecessor.

    Weights follow the linear-layer convention [num_groups, output_dim, input_dim]
    (i.e. [out_features, in_features] per expert). The fused kernel expects the
    right operand in [num_groups, K, N] layout, so weights are transposed before
    the forward call.
    """

    @staticmethod
    def forward(
        ctx: FunctionCtx, input_tensor: torch.Tensor, weights: torch.Tensor, m_split: torch.Tensor
    ) -> torch.Tensor:
        # offs[i] marks the end of group i; the kernel requires int32 offsets.
        offs = torch.cumsum(m_split, dim=0).to(torch.int32)
        ctx.weight_shape = weights.shape
        ctx.save_for_backward(
            input_tensor if ctx.needs_input_grad[1] else None, weights if ctx.needs_input_grad[0] else None, offs
        )
        if input_tensor.shape[0] == 0:
            return input_tensor.new_empty((0, weights.shape[1]))

        # out = input @ weight.T  ->  mat_b = [num_groups, K, N]
        mat_b = weights.transpose(-2, -1)
        output = _grouped_mm(input_tensor, mat_b, offs)

        return output

    @staticmethod
    def backward(ctx: FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        input_tensor, weights, offs = ctx.saved_tensors
        grad_input = None
        grad_weight = grad_output.new_zeros(ctx.weight_shape) if input_tensor is not None else None
        if grad_output.shape[0] == 0:
            if weights is not None:
                grad_input = grad_output.new_empty((0, weights.shape[2]))
            return grad_input, grad_weight, None
        grad_output = grad_output.contiguous()

        # grad_input = grad_output @ weight  (per group) -> mat_b = [num_groups, N, K]
        if weights is not None:
            grad_input = _grouped_mm(grad_output, weights, offs)

        # grad_weight = grad_output_g.T @ input_g (per group) -> [num_groups, N, K]
        if grad_weight is not None:
            start = 0
            for group_index in range(ctx.weight_shape[0]):
                end = offs[group_index].item()
                grad_weight[group_index] = grad_output[start:end].T @ input_tensor[start:end]
                start = end

        return grad_input, grad_weight, None


@register_op('grouped_matmul', 'eager', devices=('cuda',))
def grouped_matmul_cuda(
    inputs: torch.Tensor, m_split: torch.Tensor, weights: torch.Tensor, weights_layout: str = 'linear'
) -> torch.Tensor:
    """Compute ragged linear projections without changing operand precision.

    Uses ``F.grouped_mm`` when present and ``torch._grouped_mm`` on PyTorch2.9.
    The returned tensor and both first-order adjoints preserve the input dtype.
    Weights use ``[groups, output_dim, input_dim]`` by default, or
    ``[groups, input_dim, output_dim]`` when ``weights_layout='input_major'``.
    Weight gradients retain the caller's layout.
    """
    if weights_layout == 'input_major':
        weights = weights.transpose(-2, -1)
    return GroupedMatmulCUDA.apply(inputs, weights, m_split)
