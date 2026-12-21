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

"""Step5 sequence sharding after multimodal fusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from fsdp_turbo.distributed.context_parallel.batch import pad_tensor_to_group, split_tensor_to_group

from .runtime import _Step5AttentionMetadata, _prepare_attention_metadata


@dataclass(frozen=True, kw_only=True)
class _ShardMetadata(_Step5AttentionMetadata):
    """Local RoPE positions and full sequence facts for the exchanged heads."""

    ulysses_group: dist.ProcessGroup
    full: _Step5AttentionMetadata


def shard_step5_inputs(
    hidden: torch.Tensor,
    positions: torch.Tensor,
    mask: torch.Tensor,
    positions_generated: bool,
    cp_group: dist.ProcessGroup,
    ulysses_group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, _ShardMetadata]:
    """Shard fused embeddings and positions while retaining the full right-padded mask.

    Explicit positions must follow zero-based token order without packing or resets.
    Attention uses the Ulysses group after local projection and RoPE.
    """
    batch, length = hidden.shape[:2]
    if mask.shape != (batch, length):
        raise ValueError("Step5 CP requires a full two-dimensional attention mask")
    if not positions_generated:
        expected = torch.arange(length, device=hidden.device).expand(batch, -1)
        if not torch.equal(positions.expand(batch, -1), expected):
            raise ValueError("Step5 CP requires zero-based positions without packing or resets")
    mask = pad_tensor_to_group(mask.bool(), cp_group, dim=1)
    if mask.size(1) != length:
        positions = torch.arange(mask.size(1), device=hidden.device).expand(batch, -1)
    else:
        positions = positions.expand(batch, -1)
    full = _prepare_attention_metadata(mask, positions, batch, mask.size(1), positions_generated=True)
    if not full.right_padded:
        raise ValueError("Step5 CP requires a right-padding mask")
    local_positions = split_tensor_to_group(positions, cp_group)
    metadata = _ShardMetadata(
        mask,
        local_positions,
        full.valid_lengths,
        full.no_padding,
        full.right_padded,
        full.canonical_positions,
        ulysses_group=ulysses_group,
        full=full,
    )
    hidden = pad_tensor_to_group(hidden, cp_group, dim=1)
    return split_tensor_to_group(hidden, cp_group), local_positions, mask, metadata
