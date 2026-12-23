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

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".grouped_matmul_all2all_eager", __package__)
import_optional_backend("grouped_matmul_all2all", "ascendc")


def grouped_matmul_all2all(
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
    Grouped matrix multiplication followed by all-to-all communication.

    Args:
        inputs: Input tensor
        weights: Linear-layout weights [local_experts, out_features, in_features]
        group: EP group with matching gradient requirements across ranks
        send_counts: Token counts by destination rank then expert, of length EP size * local experts.
        recv_counts: Token counts by source rank then expert, of length EP size * local experts.
        shared_inputs: Optional shared expert inputs, supplied together with shared_weight.
        shared_weight: Optional shared expert weight [out_features, in_features]
        group_list_device: Optional per-expert token totals ([E_local] int64, device)
                           for backward wgrad group_list, avoiding pageable H2D sync.

    Returns:
        Output tensor(s) - expert output and optionally shared expert output
    """
    return dispatch_op(
        "grouped_matmul_all2all",
        inputs,
        weights,
        group,
        send_counts,
        recv_counts,
        shared_inputs,
        shared_weight,
        group_list_device,
    )
