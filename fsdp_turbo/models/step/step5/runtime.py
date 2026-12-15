# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Forward-local attention metadata, RoPE factors and packed batch views."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import torch
from fsdp_turbo.ops.rope import rotary_mul


@dataclass(frozen=True)
class _Step5AttentionMetadata:
    """Input facts shared only within one forward and its layer recomputation."""

    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    valid_lengths: list[int]
    no_padding: bool
    right_padded: bool
    canonical_positions: bool
    rope_factors: dict[tuple[int, float, torch.device], tuple[torch.Tensor, torch.Tensor, int]] | None = None


@lru_cache(maxsize=8)
def _compressed_causal_mask(device: torch.device) -> torch.Tensor:
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)


def step5_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    *,
    blocked_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Return BNSD attention for an explicit mask, sliding window or causal prefix."""
    # Load the public operator only when a fused path is selected.
    flash_attention = import_module("fsdp_turbo.ops.flash_attention").flash_attention

    if blocked_mask is None:
        atten_mask = _compressed_causal_mask(query.device)
        sparse_mode = 2 if sliding_window is None else 4
    else:
        atten_mask = blocked_mask.contiguous()
        sparse_mode = 1

    # Explicit masks can fully block a query row.
    return flash_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        head_num=query.size(1),
        input_layout="BNSD",
        atten_mask=atten_mask,
        scale=scale,
        pre_tockens=2147483647 if sliding_window is None else sliding_window - 1,
        next_tockens=2147483647 if sliding_window is None else 0,
        inner_precise=2 if blocked_mask is not None else 0,
        sparse_mode=sparse_mode,
    )[0]


def step5_rope_factors(
    position_ids: torch.Tensor,
    rotary_width: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build shared NeoX RoPE factors for one model forward."""
    half = rotary_width // 2
    frequencies = 1.0 / (theta ** (torch.arange(half, device=device, dtype=torch.float32) / half))
    angles = position_ids.float().unsqueeze(-1) * frequencies
    return angles.cos().contiguous(), angles.sin().contiguous(), half


def _rope_factors_for_attention(
    position_ids: torch.Tensor,
    width: int,
    theta: float,
    device: torch.device,
    metadata: _Step5AttentionMetadata | None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Read the matching forward-local RoPE factors or compute them."""
    if metadata is not None and metadata.rope_factors is not None:
        factors = metadata.rope_factors.get((width, theta, device))
        if factors is not None:
            return factors
    return step5_rope_factors(position_ids, width, theta, device)


def _prepare_attention_metadata(
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    *,
    positions_generated: bool = False,
) -> _Step5AttentionMetadata | None:
    """Collect batch mask and position facts for reuse by attention layers."""
    if attention_mask.shape != (batch_size, sequence_length):
        return None
    lengths = attention_mask.sum(dim=-1).to(torch.int64)
    mask = attention_mask.bool()
    if positions_generated:
        positions = position_ids
        canonical = mask.new_ones(())
    else:
        positions = torch.arange(sequence_length, device=attention_mask.device).expand(batch_size, -1)
        canonical = (position_ids == positions).all() if position_ids.shape == positions.shape else mask.new_zeros(())
    flags = torch.stack((mask.all(), (mask == (positions < lengths[:, None])).all(), canonical))
    # One small D2H transfer for the whole batch, rather than per layer/sample.
    values = torch.cat((lengths, flags.to(torch.int64))).tolist()
    return _Step5AttentionMetadata(
        attention_mask,
        position_ids,
        values[:batch_size],
        bool(values[-3]),
        bool(values[-2]),
        bool(values[-1]),
    )


def _apply_rope(
    tensor: torch.Tensor,
    factors: tuple[torch.Tensor, torch.Tensor, int] | None,
) -> torch.Tensor:
    """Rotate the configured prefix of the head dimension."""
    if factors is None or factors[2] == 0:
        return tensor
    cosine, sine, half = factors
    rotary_width = 2 * half
    cosine, sine = cosine.unsqueeze(2), sine.unsqueeze(2)
    cosine = torch.cat((cosine, cosine), dim=-1).contiguous()
    sine = torch.cat((sine, sine), dim=-1).contiguous()
    rotated = rotary_mul(tensor[..., :rotary_width].float().contiguous(), cosine, sine)
    return torch.cat((rotated.to(tensor.dtype), tensor[..., rotary_width:]), dim=-1)


def _pack_tnd_batch(tensor: torch.Tensor, valid_lengths: list[int]) -> torch.Tensor:
    """Pack ``[B, S, ...]`` into TND without copying uniform batches.

    GBSA's TND interface needs ``[sum(valid_lengths), ...]``.  The common
    fixed-length training case is already contiguous in batch-major order, so
    a reshape is a view and avoids the extra ``torch.cat`` allocation.  Ragged
    batches retain the existing cat path because their rows are not adjacent
    in the required packed layout.
    """
    if not valid_lengths:
        return tensor.reshape(0, *tensor.shape[2:])
    if len(set(valid_lengths)) == 1 and valid_lengths[0] == tensor.shape[1] and tensor.is_contiguous():
        return tensor.reshape(-1, *tensor.shape[2:])
    return torch.cat(
        [tensor[index, :length] for index, length in enumerate(valid_lengths)],
        dim=0,
    )


def _unpack_tnd_batch(
    packed_output: torch.Tensor,
    valid_lengths: list[int],
    sequence_length: int,
    template: torch.Tensor,
) -> torch.Tensor:
    """Restore a packed GBSA result, using a view for uniform batches."""
    if valid_lengths and len(set(valid_lengths)) == 1 and valid_lengths[0] == sequence_length:
        return packed_output.reshape(len(valid_lengths), sequence_length, *packed_output.shape[1:])

    sample_outputs = []
    offset = 0
    for batch_index, valid_length in enumerate(valid_lengths):
        sample_output = packed_output[offset : offset + valid_length]
        offset += valid_length
        if valid_length < sequence_length:
            sample_output = torch.cat(
                (sample_output, torch.zeros_like(template[batch_index, valid_length:])),
                dim=0,
            )
        sample_outputs.append(sample_output)
    return torch.stack(sample_outputs, dim=0)
