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

"""Direct adapter to the public DeepEP BF16 fused computation interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deep_ep_experimental.megamoe import SymmBuffer

from fsdp_turbo.ops.registry import register_op


@register_op("mega_moe", "ascendc", devices=("npu",))
def mega_moe_ascendc(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    probabilities: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    buffer: SymmBuffer | None = None,
    expert_offset: int = 0,
    activation: str = "swiglu",
    act_betas: float | tuple[float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused dispatch, expert computation and combine on an existing buffer."""
    from deep_ep_experimental.megamoe import bf16_mega_moe

    if buffer is None or expert_offset != 0:
        raise ValueError('MegaMoE AscendC requires a DeepEP buffer and global expert IDs.')
    output = torch.empty_like(hidden, requires_grad=False)
    counts = torch.zeros(gate_up.shape[0], dtype=torch.int32, device=hidden.device)
    try:
        buffer.x, buffer.topk_idx, buffer.topk_weights = hidden, indices, probabilities
        bf16_mega_moe(
            output,
            gate_up,
            down,
            buffer,
            cumulative_local_expert_recv_stats=counts,
            # act_betas mirrors DeepEP's overloaded activation_clamp: the
            # SwiGLU hard limit, or the (beta_gate, beta_up) softcap tuple.
            activation=activation,
            activation_clamp=act_betas,
        )
    finally:
        # DeepEP's per-call autograd state retains the required backward inputs.
        buffer.x = buffer.topk_idx = buffer.topk_weights = None
    return output, counts
