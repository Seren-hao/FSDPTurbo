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

"""Pure PyTorch reference for summed linear cross-entropy."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("cce_loss", "eager")
def cce_loss_eager(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    vocab_tile_size: int = 4096,
    ignore_index: int = -100,
    store_logits: bool = False,
    enable_dynamic_weight_grad_tiling: bool = False,
) -> torch.Tensor:
    """Compute summed linear cross-entropy with materialized FP32 logits.

    Vocabulary tiling, logits storage and dynamic weight-gradient tiling only tune fused backends.
    """
    logits = F.linear(hidden_states, head_weight).float()
    return F.cross_entropy(logits, shift_labels, ignore_index=ignore_index, reduction="sum")
