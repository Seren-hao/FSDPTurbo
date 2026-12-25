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

"""Portable eager implementation for partial_rope_hadamard."""

from functools import lru_cache

import torch

from fsdp_turbo.ops.leading_partial_rope.leading_partial_rope_eager import leading_partial_rope_eager
from fsdp_turbo.ops.registry import register_op


@lru_cache(maxsize=8)
def _hadamard_matrix(width: int, device: torch.device) -> torch.Tensor:
    matrix = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while matrix.shape[0] < width:
        matrix = torch.cat((torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)), dim=0)
    return (matrix * (width**-0.5)).contiguous()


@register_op("partial_rope_hadamard", "eager")
def partial_rope_hadamard_eager(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Apply leading interleaved partial RoPE (half-split) and normalized Hadamard transform in PyTorch."""
    rotated = leading_partial_rope_eager(hidden_states, cos_half, sin_half)
    h_mat = _hadamard_matrix(rotated.shape[-1], rotated.device)
    return torch.matmul(rotated.float(), h_mat).to(hidden_states.dtype)
