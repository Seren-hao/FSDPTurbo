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
"""Backend-dispatched grouped sigmoid top-k router selection."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import moe_gating_topk_eager  # noqa: F401

try:  # torch_npu is optional; without it the eager backend runs
    from . import moe_gating_topk_ascendc  # noqa: F401
except ImportError:
    pass


def moe_gating_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    topk_group: int,
    num_groups: int,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select and renormalize grouped sigmoid router scores.

    ``logits`` are FP32 ``[tokens, num_experts]``, ``bias`` the FP32 correction
    buffer. Returns ``(topk_weights, topk_indices)`` with the weights already
    renormalized over the selected experts and multiplied by ``scaling_factor``.
    Select the backend through the ops.moe_gating_topk configuration.
    """
    experts = logits.size(-1)
    if not 0 < topk_group <= num_groups or experts % num_groups:
        raise ValueError("Expected 0 < topk_group <= num_groups and evenly divided experts.")
    group_size = experts // num_groups
    if group_size < 2:
        raise ValueError("Grouped routing requires at least two experts per group.")
    if not 0 < top_k <= topk_group * group_size:
        raise ValueError("top_k must be positive and cannot exceed the experts in the selected groups.")
    return dispatch_op('moe_gating_topk', logits, bias, top_k, topk_group, num_groups, scaling_factor)


__all__ = ['moe_gating_topk']
