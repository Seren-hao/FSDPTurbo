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

"""Backend-dispatched leading interleaved partial RoPE producing half-split layout."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".leading_partial_rope_eager", __package__)
import_optional_backend("leading_partial_rope", "triton")


def leading_partial_rope(
    hidden_states: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved RoPE to the leading slice in half-split layout and pass the tail through.

    Args:
        hidden_states: Input BSND tensor shaped ``[B, S, H, D]``.
        cos_half: Half-width cosine table shaped ``[S, R // 2]`` or ``[B, S, R // 2]``.
        sin_half: Half-width sine table shaped ``[S, R // 2]`` or ``[B, S, R // 2]``.

    Returns:
        Tensor with the same shape and dtype as ``hidden_states`` where the first ``R``
        channels hold ``[even_rot, odd_rot]`` and the remaining channels are unchanged.
    """
    return dispatch_op("leading_partial_rope", hidden_states, cos_half, sin_half)
