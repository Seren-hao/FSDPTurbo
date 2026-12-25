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

"""Portable eager implementation for split_partial_rope."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("split_partial_rope", "eager")
def split_partial_rope_eager(
    query: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split BSND query and apply interleaved RoPE to the trailing ``2 * cos_half.shape[-1]`` dims."""
    rope_dim = cos_half.shape[-1] * 2
    nope_dim = query.shape[-1] - rope_dim
    query_nope = query[..., :nope_dim].contiguous()
    tail = query[..., nope_dim:].float()
    cos = cos_half.float()
    sin = sin_half.float()
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
    else:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = odd * cos + even * sin
    query_rope = torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(query.dtype)
    return query_nope, query_rope
