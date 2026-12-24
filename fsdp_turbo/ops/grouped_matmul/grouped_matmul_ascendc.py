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
import torch_npu

from fsdp_turbo.ops.registry import register_op


class GroupedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, weights, weights_bias, m_split, group_list_type, weights_layout):
        # Due to ascend gmm kernel k split limitations, we need a tensor m_split, not a tensor List.
        if not isinstance(m_split, torch.Tensor):
            ctx.group_list = torch.tensor(m_split, device=input_tensor.device, dtype=torch.int64)
        else:
            ctx.group_list = m_split

        ctx.group_list_type = group_list_type
        ctx.weights_layout = weights_layout
        ctx.weight_shape = weights.shape
        if weights.dim() == 4:
            weights = weights.reshape(weights.shape[0], weights.shape[2], weights.shape[3])
        if weights.dim() != 3:
            raise ValueError(f"grouped_matmul expects 3-D/4-D expert weights, got shape {tuple(weights.shape)}")
        # The op consumes one stacked input-major [G, K, N] weight. The linear
        # convention is transposed as a view; the layout is explicit because
        # square weights cannot be told apart by shape.
        weights_kn = weights if weights_layout == "input_major" else weights.transpose(1, 2)
        ctx.save_for_backward(
            input_tensor if ctx.needs_input_grad[1] else None, weights if ctx.needs_input_grad[0] else None
        )

        fwd_output = torch_npu.npu_grouped_matmul(
            [input_tensor],
            [weights_kn],
            bias=weights_bias,
            group_list=ctx.group_list,
            split_item=2,
            group_type=0,
            group_list_type=ctx.group_list_type,
        )[0]
        return fwd_output

    @staticmethod
    def backward(ctx, grad_output):
        group_list = ctx.group_list
        inp, weights = ctx.saved_tensors
        group_list_type = ctx.group_list_type

        grad = grad_weight = None
        if weights is not None:
            # dX = grad_output @ W: the op wants W in [G, N, K] layout. Linear
            # weights already are [G, N, K]; input-major weights need a view.
            dx_weight = weights.transpose(1, 2) if ctx.weights_layout == "input_major" else weights
            grad = torch_npu.npu_grouped_matmul(
                [grad_output],
                [dx_weight],
                bias=None,
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=group_list_type,
            )[0]

        if inp is not None:
            if ctx.weights_layout == "linear":
                # dW = grad_output^T @ inp produces contiguous [G, N, K] directly.
                grad_weight = torch_npu.npu_grouped_matmul(
                    [grad_output.T],
                    [inp],
                    bias=None,
                    group_list=group_list,
                    split_item=3,
                    group_type=2,
                    group_list_type=group_list_type,
                )[0]
            else:
                # dW = inp^T @ grad_output produces input-major [G, K, N].
                grad_weight = torch_npu.npu_grouped_matmul(
                    [inp.T],
                    [grad_output],
                    bias=None,
                    group_list=group_list,
                    split_item=3,
                    group_type=2,
                    group_list_type=group_list_type,
                )[0]
            if grad_weight.shape != ctx.weight_shape:
                grad_weight = grad_weight.reshape(ctx.weight_shape)
        return grad, grad_weight, None, None, None, None


@register_op('grouped_matmul', 'ascendc', devices=('npu',))
def grouped_matmul_ascendc(
    inputs: torch.Tensor, m_split: torch.Tensor | list[int], weights: torch.Tensor, weights_layout: str = "linear"
) -> torch.Tensor:
    """Run ragged expert projections on NPU with the caller's weight layout."""
    return GroupedMatmul.apply(inputs, weights, None, m_split, 1, weights_layout)
