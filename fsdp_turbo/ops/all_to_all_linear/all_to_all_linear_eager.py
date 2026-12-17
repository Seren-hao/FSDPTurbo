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

"""Differentiable torch implementation of all-to-all followed by linear."""

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("all_to_all_linear", "eager")
def _all_to_all_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    comm_mode: str | None = None,
) -> torch.Tensor:
    del comm_mode
    size = dist.get_world_size(group)
    if size == 1:
        return F.linear(inputs, weight)
    sent = inputs.contiguous()
    received = dist_nn.all_to_all_single(torch.empty_like(sent), sent, group=group)
    local_tokens = inputs.shape[0] // size
    exchanged = received.view(size, local_tokens, inputs.shape[1]).transpose(0, 1).flatten(1)
    return F.linear(exchanged, weight)
