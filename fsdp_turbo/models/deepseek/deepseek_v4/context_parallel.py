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
"""DeepSeek-V4 attention semantics for context-parallel execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_gather_tensor_autograd

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import TNDPlan, local_segments

from .tnd import TNDMetadata


def build_raw_attention_mask(
    full_attention_mask: torch.Tensor | None,
    global_position_ids: torch.Tensor,
    query_indices: torch.Tensor,
    batch_size: int,
    dtype: torch.dtype,
    sliding_window: int | None,
) -> torch.Tensor:
    """Build the causal mask in global token coordinates, preserving packed documents."""
    global_length = global_position_ids.shape[-1]
    query_length = query_indices.numel()
    key_indices = torch.arange(global_length, device=global_position_ids.device)
    distance = query_indices.view(1, -1, 1) - key_indices.view(1, 1, -1)
    allowed = distance >= 0
    if sliding_window is not None:
        allowed = allowed & (distance < sliding_window)

    if full_attention_mask is None:
        key_positions = global_position_ids.expand(batch_size, -1)
        first_dummy_value = key_positions[:, :1] - 1
        position_diff = torch.diff(key_positions, prepend=first_dummy_value, dim=-1)
        document_ids = (position_diff != 1).cumsum(-1)
        query_document_ids = document_ids.index_select(-1, query_indices)
        allowed = allowed & (query_document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)).unsqueeze(1)
    else:
        allowed = allowed & full_attention_mask.to(torch.bool).view(batch_size, 1, 1, global_length)

    raw_mask = torch.zeros(
        (batch_size, 1, query_length, global_length),
        dtype=dtype,
        device=global_position_ids.device,
    )
    return raw_mask.masked_fill(~allowed, torch.finfo(dtype).min)


def deepseek_v4_cp_attention_forward(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: object,
    query_indices: torch.Tensor,
    cp_state: dict[str, object],
    group: object,
    gather_tensor: Callable[[torch.Tensor, object, int], torch.Tensor],
    kwargs: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute DeepSeek-V4 attention using CP-prepared global compressor inputs."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        eager_attention_forward,
    )

    from .modeling import apply_rotary_pos_emb

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    cos, sin = position_embeddings[module.rope_layer_type]

    q_residual = module.q_a_norm(module.q_a_proj(hidden_states))
    query = module.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
    query = module.q_b_norm(query)
    query = apply_rotary_pos_emb(query, cos, sin)

    key_value = module.kv_norm(module.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
    key_value = apply_rotary_pos_emb(key_value, cos, sin)

    global_position_ids = cp_state["position_ids"]
    compressed_kv = None
    block_bias = None
    indexer_details = None
    needs_indexer_loss = (
        module.training
        and torch.is_grad_enabled()
        and module.layer_type == "compressed_sparse_attention"
        and bool(getattr(module.config, "indexer_loss_coeff", 0.0))
    )
    if module.compressor is not None:
        global_hidden_states = gather_tensor(hidden_states, group, 1)
        global_q_residual = gather_tensor(q_residual, group, 1)
        if needs_indexer_loss:
            compressed_kv, block_bias, indexer_details = module.compressor(
                global_hidden_states,
                global_q_residual,
                global_position_ids,
                None,
                module.layer_idx,
                return_scores=True,
            )
        else:
            compressed_kv, block_bias = module.compressor(
                global_hidden_states,
                global_q_residual,
                global_position_ids,
                None,
                module.layer_idx,
            )
    kwargs["_fsdp_turbo_prepared_compressed_kv"] = compressed_kv

    attention_mask = build_raw_attention_mask(
        cp_state["attention_mask"],
        global_position_ids,
        query_indices,
        hidden_states.shape[0],
        query.dtype,
        module.sliding_window,
    )
    if compressed_kv is not None:
        if block_bias is None:
            attention_mask = F.pad(attention_mask, (0, compressed_kv.shape[2]), value=0.0)
        else:
            if query_indices.numel() != global_position_ids.shape[-1]:
                rank_start = int(query_indices[0])
                block_bias = block_bias.narrow(-2, rank_start, query_indices.numel())
            attention_mask = torch.cat([attention_mask, block_bias.to(attention_mask.dtype)], dim=-1)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        module.config._attn_implementation,
        eager_attention_forward,
    )
    attn_output, attn_weights = attention_interface(
        module,
        query,
        key_value,
        key_value,
        attention_mask,
        dropout=0.0 if not module.training else module.attention_dropout,
        scaling=module.scaling,
        sliding_window=module.sliding_window,
        s_aux=module.sinks,
        **kwargs,
    )

    if indexer_details is not None and indexer_details[1].shape[-1]:
        indices, scores = indexer_details
        local_query_indices = query_indices
        local_attention_mask = attention_mask[..., : global_position_ids.shape[-1]]
        # Ulysses passes global query_indices while query and attn_output stay local.
        if query_indices.numel() != query.shape[2]:
            local_length = query.shape[2]
            rank_start = dist.get_rank(group) * local_length
            local_query_indices = query_indices.narrow(0, rank_start, local_length)
            local_attention_mask = local_attention_mask.narrow(-2, rank_start, local_length)
        attn_output = module.attach_indexer_objective(
            attn_output,
            query,
            compressed_kv,
            indices.index_select(1, local_query_indices),
            scores.index_select(1, local_query_indices),
            global_position_ids.index_select(-1, local_query_indices),
            raw_key=gather_tensor(key_value.detach(), group, 2),
            raw_attention_mask=local_attention_mask,
        )

    attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
    grouped = attn_output.reshape(*input_shape, module.config.o_groups, -1)
    grouped = module.o_a_proj(grouped).flatten(2)
    return module.o_b_proj(grouped), attn_weights


def expose_deepseek_v4_context_parallel_capability(model: torch.nn.Module) -> None:
    """Expose the model-native CP capability on stock HF DeepSeek-V4 backbones."""
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4Attention,
        DeepseekV4Model,
    )

    for module in model.modules():
        if not isinstance(module, DeepseekV4Model):
            continue
        if callable(getattr(module, "context_parallel_attention_forward", None)) and isinstance(
            getattr(module, "context_parallel_attention_class", None), type
        ):
            continue
        module.context_parallel_attention_class = DeepseekV4Attention
        module.context_parallel_attention_forward = deepseek_v4_cp_attention_forward


@dataclass
class AttentionPreprocess:
    """Local queries and their document-aligned KV prefixes."""

    hidden_states: torch.Tensor
    q_residual: torch.Tensor
    position_ids: torch.Tensor
    query: torch.Tensor
    key_value: torch.Tensor
    attention_mask: torch.Tensor | None = None
    kv_hidden_states: torch.Tensor | None = None


def _gather(value, group, dim):
    if dist.get_world_size(group) == 1:
        return value
    return all_gather_tensor_autograd(value.contiguous(), dim, group)


def packed_positions(
    source: torch.Tensor, cu_seqlens: torch.Tensor, rank: int = 0, world_size: int = 1
) -> tuple[torch.Tensor, list[list[tuple[int, int]]]]:
    """Reset positions per document and select the local slice of a packed stream."""
    batch, length = source.shape[:2]
    bounds = cu_seqlens.tolist()
    invalid_layout = batch != 1 or cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64)
    if (
        invalid_layout
        or len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != world_size * length
        or any(end <= start for start, end in pairwise(bounds))
    ):
        raise ValueError("cu_seqlens must delimit the global packed input [1, world_size * local_length].")
    documents = list(pairwise(bounds))
    positions = torch.cat([torch.arange(end - start, device=source.device) for start, end in documents])
    return positions[None, rank * length : (rank + 1) * length], [documents]


def prepare_context_parallel_positions(
    source: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    group: dist.ProcessGroup,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[list[tuple[int, int]]]]:
    """Prepare local RoPE positions and global document bounds before the backbone.

    Shards must be equal length and contiguous in group-rank order. Padding is
    unsupported; global cu_seqlens or position resets delimit packed documents.
    """
    if attention_mask is not None:
        raise ValueError("SMLA CP expects unpadded inputs or packed position_ids, not an attention mask.")
    batch, length = source.shape[:2]
    rank, world_size = dist.get_rank(group), dist.get_world_size(group)
    if cu_seqlens is not None:
        return packed_positions(source, cu_seqlens, rank, world_size)
    if position_ids is None:
        positions = torch.arange(rank * length, (rank + 1) * length, device=source.device)[None].expand(batch, -1)
        return positions, [[(0, world_size * length)] for _ in range(batch)]
    position_ids = position_ids.expand(batch, -1)
    if world_size == 1:
        full_positions = position_ids
    else:
        gathered = [torch.empty_like(position_ids) for _ in range(world_size)]
        dist.all_gather(gathered, position_ids.contiguous(), group=group)
        full_positions = torch.cat(gathered, dim=1)
    starts = torch.ones_like(full_positions, dtype=torch.bool)
    starts[:, 1:] = full_positions[:, 1:] != full_positions[:, :-1] + 1
    rows, offsets = starts.nonzero(as_tuple=True)
    metadata = torch.stack((rows, offsets, full_positions[rows, offsets]), dim=-1).cpu().tolist()
    boundaries = [[] for _ in range(batch)]
    for row, offset, position in metadata:
        if position != 0:
            raise ValueError("Each packed document must start at position zero.")
        boundaries[row].append(offset)
    documents = [list(zip(row, row[1:] + [full_positions.size(1)])) for row in boundaries]
    return position_ids, documents


def packed_metadata(documents: list[tuple[int, int]], offset: int, query_positions: torch.Tensor) -> TNDMetadata:
    """Retain the first intersecting document's prefix and clip the last at the shard end."""
    length = query_positions.shape[1]
    bounds = [0] + [end for _, end in documents]
    cuts = list(range(0, bounds[-1] + 1, length))
    rank = offset // length
    plan = TNDPlan(
        docs=tuple(local_segments(bounds, cuts, rank)),
        cu_ends=tuple(bounds),
        cuts=tuple(cuts),
        local_start=offset,
        local_end=offset + length,
        segment_lengths=(length,) * (len(cuts) - 1),
        exchange_style="full_prefix",
        window=0,
        rank=rank,
        world_size=len(cuts) - 1,
    )
    q, kv, _ = plan.cu_seqlens(0)
    return TNDMetadata(q, kv, query_positions)


@dataclass
class ContextParallelPreprocess:
    """Prepare CP data without performing projections, compression or attention."""

    group: dist.ProcessGroup
    documents: list[list[tuple[int, int]]]
    hidden_states: torch.Tensor
    position_ids: torch.Tensor
    full_hidden_states: torch.Tensor | None
    offset: int

    @classmethod
    def prepare(
        cls,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        documents: list[list[tuple[int, int]]] | None,
        group: dist.ProcessGroup,
        needs_compression: bool,
    ) -> ContextParallelPreprocess:
        """Gather compression inputs before the shared attention forward computes Q/KV."""
        if documents is None:
            raise ValueError("SMLA CP requires document boundaries from DeepseekV4Model.")
        full_hidden = _gather(hidden_states, group, 1) if needs_compression else None
        offset = dist.get_rank(group) * hidden_states.size(1)
        return cls(group, documents, hidden_states, position_ids, full_hidden, offset)

    def pack(
        self, query: torch.Tensor, key_value: torch.Tensor, q_residual: torch.Tensor, metadata: TNDMetadata
    ) -> AttentionPreprocess:
        """Keep all local queries and the contiguous span of their document prefixes."""
        stop = self.offset + metadata.total_q
        first = stop - metadata.total_kv
        full_kv = _gather(key_value, self.group, 2)
        packed = AttentionPreprocess(
            self.hidden_states,
            q_residual,
            self.position_ids,
            query,
            full_kv[:, :, first:stop],
            kv_hidden_states=None if self.full_hidden_states is None else self.full_hidden_states[:, first:stop],
        )
        return packed

    def split(
        self, query: torch.Tensor, key_value: torch.Tensor, q_residual: torch.Tensor
    ) -> Iterator[AttentionPreprocess]:
        """Gather projected KV and expose document-local query/prefix views."""
        full_kv = _gather(key_value, self.group, 2)
        length = self.hidden_states.size(1)
        for batch, documents in enumerate(self.documents):
            row = slice(batch, batch + 1)
            for begin, end in documents:
                first, last = max(begin, self.offset), min(end, self.offset + length)
                if first >= last:
                    continue
                local = slice(first - self.offset, last - self.offset)
                yield AttentionPreprocess(
                    self.hidden_states[row, local],
                    q_residual[row, local],
                    self.position_ids[row, local],
                    query[row, :, local],
                    full_kv[row, :, begin:last],
                    kv_hidden_states=(
                        None if self.full_hidden_states is None else self.full_hidden_states[row, begin:last]
                    ),
                )

    def restore(self, outputs: list[torch.Tensor]) -> torch.Tensor:
        """Restore local batch order and retain collective backward on empty compression windows."""
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        output = output.reshape(*self.hidden_states.shape[:2], *output.shape[2:])
        if self.full_hidden_states is not None:
            output = output + self.full_hidden_states.reshape(-1)[0] * 0
        return output
