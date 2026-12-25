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

"""Portable eager implementation for leading_partial_rope."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("leading_partial_rope", "eager")
def leading_partial_rope_eager(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Rotate leading interleaved pairs into half-split ``[even_rot, odd_rot]`` plus trailing pass-through."""
    rope_dim = cos_half.shape[-1] * 2
    lead = hidden_states[..., :rope_dim].float()
    tail = hidden_states[..., rope_dim:]
    cos = cos_half.float()
    sin = sin_half.float()
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
    else:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    even = lead[..., 0::2]
    odd = lead[..., 1::2]
    out_even = (even * cos - odd * sin).to(hidden_states.dtype)
    out_odd = (odd * cos + even * sin).to(hidden_states.dtype)
    return torch.cat((out_even, out_odd, tail), dim=-1)
