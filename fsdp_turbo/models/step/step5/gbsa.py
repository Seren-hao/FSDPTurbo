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

"""Step5 packing and autograd for the TND block-sparse attention kernel."""

import torch

from fsdp_turbo.ops.block_sparse_attention import block_sparse_attention

from .runtime import _pack_tnd_batch, _unpack_tnd_batch


class _GbsaAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, indices, counts, backward_indices, backward_counts, cu_q, cu_kv, max_q, max_kv):
        scale = query.size(-1) ** -0.5
        output, lse = block_sparse_attention(
            query,
            key,
            value,
            indices,
            scale,
            block_size=8,
            layout="TND",
            counts=counts,
            cu_seqlens=(cu_q, cu_kv),
            max_seqlen_q=max_q,
            max_seqlen_kv=max_kv,
        )
        ctx.save_for_backward(query, key, value, output, lse, backward_indices, backward_counts, cu_q, cu_kv)
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, output, lse, indices, counts, cu_q, cu_kv = ctx.saved_tensors
        dq, dk, dv = block_sparse_attention(
            query,
            key,
            value,
            indices,
            ctx.scale,
            block_size=8,
            layout="TND",
            counts=counts,
            cu_seqlens=(cu_q, cu_kv),
            backward=(grad_output, output, lse),
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


def _gbsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Run one sparse tail against a single, potentially longer KV prefix."""
    query_length, key_length = query.size(0), key.size(0)
    cu_q = torch.tensor([0, query_length], dtype=torch.int64, device=query.device)
    cu_kv = torch.tensor([0, key_length], dtype=torch.int64, device=query.device)
    return _GbsaAutograd.apply(
        query,
        key,
        value,
        indices,
        counts,
        indices.unsqueeze(0),
        counts.unsqueeze(0),
        cu_q,
        cu_kv,
        query_length,
        key_length,
    )


def _packed_gbsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sample_indices: list[torch.Tensor],
    sample_counts: list[torch.Tensor],
    valid_lengths: list[int],
) -> torch.Tensor:
    """Pack valid prefixes and keep batch-local indices for CANN backward."""
    batch, max_length = len(valid_lengths), max(valid_lengths)
    kv_heads, capacity = sample_indices[0].size(0), sample_indices[0].size(-1)
    backward_indices = sample_indices[0].new_full((batch, kv_heads, max_length, capacity), -1)
    backward_counts = sample_counts[0].new_zeros((batch, kv_heads, max_length))
    for sample, (indices, counts, length) in enumerate(zip(sample_indices, sample_counts, valid_lengths)):
        backward_indices[sample, :, :length] = indices
        backward_counts[sample, :, :length] = counts
    lengths = torch.tensor(valid_lengths, dtype=torch.int64, device=query.device)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    output = _GbsaAutograd.apply(
        _pack_tnd_batch(query, valid_lengths),
        _pack_tnd_batch(key, valid_lengths),
        _pack_tnd_batch(value, valid_lengths),
        torch.cat(sample_indices, dim=1),
        torch.cat(sample_counts, dim=1),
        backward_indices,
        backward_counts,
        offsets,
        offsets,
        max_length,
        max_length,
    )
    return _unpack_tnd_batch(output, valid_lengths, query.size(1), query)
