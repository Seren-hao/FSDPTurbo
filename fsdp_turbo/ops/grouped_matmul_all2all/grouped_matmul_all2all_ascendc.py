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

import torch
import torch_npu

from fsdp_turbo.ops.registry import register_op


class GroupedMatmulAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, inputs, weights, group, send_counts, recv_counts, shared_inputs, shared_weight, group_list_device=None
    ):
        rank = torch.distributed.get_rank(group)
        global_rank = torch.distributed.get_global_rank(group, rank)
        hcomm = group._get_backend(inputs.device).get_hccl_comm_name(global_rank)
        ep_world_size = torch.distributed.get_world_size(group)

        if torch.is_tensor(send_counts):
            send_counts = send_counts.tolist()
        if torch.is_tensor(recv_counts):
            recv_counts = recv_counts.tolist()

        output, shared_output = torch_npu.npu_gmm_alltoallv(
            inputs,
            weights,
            hcomm,
            ep_world_size,
            send_counts,
            recv_counts,
            mm_x=shared_inputs,
            mm_weight=shared_weight,
            trans_gmm_weight=True,
            trans_mm_weight=shared_weight is not None,
        )

        ctx.save_for_backward(
            inputs if ctx.needs_input_grad[1] else None,
            weights if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] else None,
            shared_inputs if ctx.needs_input_grad[6] else None,
            shared_weight if ctx.needs_input_grad[5] else None,
        )
        ctx.hcomm = hcomm
        ctx.ep_world_size = ep_world_size
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group_list_device = group_list_device if ctx.needs_input_grad[1] else None
        return output, shared_output

    @staticmethod
    def backward(ctx, *grad_output):
        output_grad, shared_output_grad = grad_output
        inputs, weights, shared_inputs, shared_weight = ctx.saved_tensors
        hcomm = ctx.hcomm
        ep_world_size = ctx.ep_world_size
        send_counts = ctx.send_counts
        recv_counts = ctx.recv_counts

        inputs_grad = shared_inputs_grad = permute_grad = None
        if weights is not None:
            inputs_grad, shared_inputs_grad, permute_grad = torch_npu.npu_alltoallv_gmm(
                output_grad,
                weights,
                hcomm,
                ep_world_size,
                recv_counts,
                send_counts,
                mm_x=shared_output_grad if shared_weight is not None else None,
                mm_weight=shared_weight,
                permute_out_flag=inputs is not None,
            )
            if not ctx.needs_input_grad[0]:
                inputs_grad = None
            if shared_weight is None:
                shared_inputs_grad = None
        elif shared_weight is not None:
            shared_inputs_grad = shared_output_grad @ shared_weight

        weights_grad = None
        if inputs is not None:
            if ctx.group_list_device is not None:
                group_list = ctx.group_list_device
            else:
                num_cols = len(send_counts) // ep_world_size
                group_list_chunk = [send_counts[i * num_cols : (i + 1) * num_cols] for i in range(ep_world_size)]
                group_list = [sum(col) for col in zip(*group_list_chunk)]
                group_list = torch.tensor(group_list, dtype=torch.int64, device=weights.device)
            weights_grad = torch_npu.npu_grouped_matmul(
                [permute_grad.T],
                [inputs],
                bias=None,
                group_list=group_list,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]

        shared_weight_grad = None if shared_inputs is None else torch.matmul(shared_output_grad.T, shared_inputs)
        return inputs_grad, weights_grad, None, None, None, shared_inputs_grad, shared_weight_grad, None


@register_op("grouped_matmul_all2all", "ascendc", devices=("npu",))
def grouped_matmul_all2all_ascendc(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    send_counts: torch.Tensor | list[int],
    recv_counts: torch.Tensor | list[int],
    shared_inputs: torch.Tensor | None = None,
    shared_weight: torch.Tensor | None = None,
    group_list_device: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the fused grouped projection and AllToAllV on an Ascend device."""
    output = GroupedMatmulAllToAll.apply(
        inputs, weights, group, send_counts, recv_counts, shared_inputs, shared_weight, group_list_device
    )
    if shared_inputs is not None:
        return output[0], output[1]
    return output[0]
