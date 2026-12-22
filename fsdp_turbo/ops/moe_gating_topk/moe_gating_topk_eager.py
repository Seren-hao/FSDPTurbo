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
"""Reference grouped sigmoid top-k router selection."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op('moe_gating_topk', 'eager')
def moe_gating_topk_eager(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    topk_group: int,
    num_groups: int,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select and renormalize grouped sigmoid scores in plain tensor ops."""
    scores = logits.sigmoid()
    ranking = scores + bias
    if topk_group != num_groups:
        grouped = ranking.unflatten(-1, (num_groups, -1))
        strength = grouped.topk(2, dim=-1).values.sum(dim=-1)
        selected = strength.topk(topk_group, sorted=False).indices
        excluded = torch.ones_like(strength, dtype=torch.bool).scatter_(1, selected, False)
        grouped.masked_fill_(excluded.unsqueeze(-1), -torch.inf)

    # Bias affects selection only. Normalize the original sigmoid scores.
    indices = ranking.topk(top_k, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-20)
    return weights * scaling_factor, indices
