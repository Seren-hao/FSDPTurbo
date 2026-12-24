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
import torch.distributed.nn.functional as dist_nn

from fsdp_turbo.ops.registry import register_op


@register_op("grouped_matmul_all2all", "eager")
def grouped_matmul_all2all_eager(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    send_counts: torch.Tensor | list[int],
    recv_counts: torch.Tensor | list[int],
    shared_inputs: torch.Tensor | None = None,
    shared_weight: torch.Tensor | None = None,
    group_list_device: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """
    Eager implementation of grouped_matmul_all2all.

    This performs grouped matrix multiplication followed by all-to-all communication.
    For CPU, we simulate the operation using standard distributed operations.

    Args:
        inputs: Input tensor
        weights: Weight tensor
        group: Process group for distributed communication
        send_counts: Token counts by destination rank then expert
        recv_counts: Token counts by source rank then expert
        shared_inputs: Optional shared expert inputs
        shared_weight: Optional shared expert weight

    Returns:
        Output tensor(s) - expert output and optionally shared expert output
    """
    world_size = torch.distributed.get_world_size(group)

    if torch.is_tensor(send_counts):
        send_counts = send_counts.tolist()
    if torch.is_tensor(recv_counts):
        recv_counts = recv_counts.tolist()

    # send_counts/recv_counts are per-expert (length == world_size * num_experts),
    # but all_to_all_single requires per-rank (length == world_size), so sum the
    # expert counts belonging to each rank.
    num_cols = len(send_counts) // world_size

    # Compute per-expert group_sizes for grouped matmul splitting
    group_list_chunk = [send_counts[i * num_cols : (i + 1) * num_cols] for i in range(world_size)]
    group_sizes = [sum(col) for col in zip(*group_list_chunk)]

    # Sum per-rank for all_to_all_single
    send_counts_per_rank = [sum(chunk) for chunk in group_list_chunk]
    recv_counts_per_rank = [sum(recv_counts[i * num_cols : (i + 1) * num_cols]) for i in range(world_size)]

    # Perform grouped matrix multiplication first
    output_chunks = []
    start_idx = 0
    for i, size in enumerate(group_sizes):
        end_idx = start_idx + size
        chunk = inputs[start_idx:end_idx]
        # Perform matrix multiplication with corresponding weight
        output_chunk = torch.matmul(chunk, weights[i].t())
        output_chunks.append(output_chunk)
        start_idx = end_idx

    # Concatenate results
    gmm_output = torch.cat(output_chunks, dim=0)

    # Perform all-to-all communication
    blocks = gmm_output.split([count for column in zip(*group_list_chunk) for count in column])
    send_tensor = torch.cat([block for rank in range(world_size) for block in blocks[rank::world_size]])
    total_recv = sum(recv_counts_per_rank)
    recv_tensor = torch.empty(
        (total_recv,) + tuple(send_tensor.shape[1:]), dtype=send_tensor.dtype, device=send_tensor.device
    )

    # Perform all-to-all
    recv_tensor = dist_nn.all_to_all_single(
        recv_tensor, send_tensor.contiguous(), recv_counts_per_rank, send_counts_per_rank, group=group
    )

    output = recv_tensor

    # Handle shared expert if provided
    shared_output = None
    if shared_inputs is not None and shared_weight is not None:
        shared_output = torch.matmul(shared_inputs, shared_weight.t())

    if shared_inputs is not None:
        return output, shared_output
    return output
