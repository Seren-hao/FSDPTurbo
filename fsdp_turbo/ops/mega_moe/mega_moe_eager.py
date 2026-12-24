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

"""Local pure-PyTorch expert math; distributed collectives belong to the caller."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deep_ep_experimental.megamoe import SymmBuffer

from torch.nn import functional

from fsdp_turbo.ops.registry import register_op


def _situglu_reference(states: torch.Tensor, act_betas: tuple[float, float] | None) -> torch.Tensor:
    """SiTU-GLU softcaps in the input dtype; a missing payload defaults to the DeepEP (4.0, 25.0)."""
    beta_gate, beta_up = act_betas if act_betas is not None else (4.0, 25.0)
    gate, up = states.chunk(2, dim=-1)
    activated_gate = beta_gate * torch.tanh(gate / beta_gate) * torch.sigmoid(gate)
    if beta_up:
        up = beta_up * torch.tanh(up / beta_up)
    return activated_gate * up


@register_op("mega_moe", "eager")
def mega_moe_eager(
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
    """Compute local expert contributions in native DS-V4.1 arithmetic order.

    FP64 inputs keep FP64 for gradcheck; BF16/FP32 activations and expert sums
    use FP32. Unused experts retain zero gradients, including on empty ranks.
    The caller combines contributions across ranks and casts the final sum.
    """
    if buffer is not None:
        raise ValueError('The eager MegaMoE backend requires the reference EP layout, not a DeepEP buffer.')
    if activation not in ('swiglu', 'situglu'):
        raise ValueError(f'MegaMoE requires activation swiglu or situglu, got {activation!r}.')
    accumulation_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    output = hidden.to(accumulation_dtype) * 0
    # Connect unused weights and router probabilities without reading their values.
    output = output + (
        gate_up.reshape(-1)[:0].sum() + down.reshape(-1)[:0].sum() + probabilities.reshape(-1)[:0].sum()
    ).to(accumulation_dtype)
    # act_betas carries the hard clamp limit on the SwiGLU branch.
    clamp_limit = act_betas
    counts = []
    for expert in range(gate_up.shape[0]):
        rows, slots = torch.where(indices == expert + expert_offset)
        states = functional.linear(hidden[rows], gate_up[expert]).to(accumulation_dtype)
        if activation == "situglu":
            intermediate = _situglu_reference(states, act_betas) * probabilities[rows, slots, None]
        else:
            gate, up = states.chunk(2, dim=-1)
            if clamp_limit and clamp_limit > 0:
                gate = gate.clamp(max=clamp_limit)
                up = up.clamp(-clamp_limit, clamp_limit)
            intermediate = functional.silu(gate) * up * probabilities[rows, slots, None]
        contribution = functional.linear(intermediate.to(hidden.dtype), down[expert])
        output = output.index_add(0, rows, contribution.to(accumulation_dtype))
        counts.append(rows.numel())
    return output, torch.tensor(counts, dtype=torch.int32, device=hidden.device)
