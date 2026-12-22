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
"""CANN grouped sigmoid top-k router selection."""

import torch
import torch_npu

from fsdp_turbo.ops.registry import register_op


@register_op('moe_gating_topk', 'ascendc', devices=('npu',))
def moe_gating_topk_ascendc(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    topk_group: int,
    num_groups: int,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select scores with the fused gating kernel (grouped sigmoid + renorm)."""
    if not hasattr(torch_npu, 'npu_moe_gating_top_k'):
        raise ModuleNotFoundError('torch_npu.npu_moe_gating_top_k is unavailable in this build')
    topk_weights, topk_indices, _ = torch_npu.npu_moe_gating_top_k(
        logits,
        top_k,
        bias=bias,
        k_group=topk_group,
        group_count=num_groups,
        group_select_mode=1,
        renorm=1,
        norm_type=1,
        out_flag=torch.is_grad_enabled(),
        routed_scaling_factor=scaling_factor,
        eps=1e-20,
    )
    return topk_weights, topk_indices.to(torch.int64)
