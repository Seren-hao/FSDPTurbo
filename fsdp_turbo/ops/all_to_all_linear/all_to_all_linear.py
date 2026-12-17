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

"""Dispatch an equal-split all-to-all and dense projection."""

import torch
import torch.distributed as dist

from fsdp_turbo.ops.registry import dispatch_op

from . import all_to_all_linear_ascendc, all_to_all_linear_eager  # noqa: F401


def all_to_all_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    comm_mode: str | None = None,
) -> torch.Tensor:
    """Restore local tokens and project them with a bias-free linear layer.

    Each rank supplies [global_tokens, local_features], with equally sized
    token chunks ordered by group rank. Features are concatenated in group
    rank order to match weight [out_features, global_features]. Returns
    [local_tokens, out_features]. The eager backend uses torch collectives.
    """
    return dispatch_op("all_to_all_linear", inputs, weight, group, comm_mode)
