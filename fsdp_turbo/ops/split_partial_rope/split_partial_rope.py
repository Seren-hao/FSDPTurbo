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

"""Backend-dispatched split + trailing interleaved partial RoPE for BSND queries."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".split_partial_rope_eager", __package__)
import_optional_backend("split_partial_rope", "triton")


def split_partial_rope(
    query: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split BSND query into unrotated prefix and interleaved-RoPE trailing slice.

    Args:
        query: Input BSND tensor shaped ``[B, S, H, D]``.
        cos_half: Half-width cosine table shaped ``[S, R // 2]`` or ``[B, S, R // 2]``.
        sin_half: Half-width sine table shaped ``[S, R // 2]`` or ``[B, S, R // 2]``.

    Returns:
        Tuple ``(query_nope, query_rope)`` of shapes ``[B, S, H, D - R]`` and ``[B, S, H, R]``.
    """
    return dispatch_op("split_partial_rope", query, cos_half, sin_half)
