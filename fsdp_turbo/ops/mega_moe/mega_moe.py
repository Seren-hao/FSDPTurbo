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

"""Pure computation interface for fused BF16 or local reference experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deep_ep_experimental.megamoe import SymmBuffer

from fsdp_turbo.ops.registry import dispatch_op

from . import mega_moe_ascendc, mega_moe_eager  # noqa: F401


def mega_moe(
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
    """Compute experts from prepared inputs, with no model or EP scheduling.

    Backend selection follows the operator registry. A DeepEP buffer requires
    the fused dispatch/compute/combine layout. Without
    one, the eager reference returns local expert contributions in FP32/FP64;
    the caller owns EP gather/reduce and final output conversion. Inputs use
    [M,H], routing [M,K], Gate/Up [E,2I,H] and Down [E,H,I]. The result includes
    int32 local expert counts. Expert IDs have no gradient.

    ``activation`` selects the expert FFN and fixes the meaning of
    ``act_betas``: ``"swiglu"`` (default) applies SiLU with ``act_betas`` as
    the optional hard clamp limit (``None`` disables), ``"situglu"`` applies
    the SiTU-GLU softcaps ``act_betas`` ``(beta_gate, beta_up)`` where
    ``beta_up`` 0 keeps the up branch linear and ``None`` defaults to
    ``(4.0, 25.0)``.
    """
    return dispatch_op(
        "mega_moe",
        hidden,
        indices,
        probabilities,
        gate_up,
        down,
        buffer=buffer,
        expert_offset=expert_offset,
        activation=activation,
        act_betas=act_betas,
    )
