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

"""Step5 sparse prefix/tail execution without additional parameter owners."""

from __future__ import annotations

from collections.abc import Callable
import torch
from torch.utils.checkpoint import checkpoint
from fsdp_turbo.distributed.context_parallel.communication import kv_all_gather_forward_reduce_scatter_backward
from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all

from .context_parallel import _ShardMetadata
from .gbsa import _gbsa_attention, _packed_gbsa_attention
from .indexer import _region_auxiliary_loss, _step5_gbsa_select_long_tail_regions, _step5_gbsa_all_select_prefix_indices
from .runtime import _Step5AttentionMetadata, step5_flash_attention

_INDEXED_FA_QUERY_CHUNK_SIZE = 1024


def _indexed_sparse_attention_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    region_ids: torch.Tensor,
    query_start: int,
    region_size: int,
    scale: float,
) -> torch.Tensor:
    """Convert one chunk of region IDs to a per-KV-group mask and run FA.

    Q/K/V are [tokens, heads, dim]. Region IDs are [KV heads, query tokens, K].
    ID -1 is padding. The current region is visible up to the query.
    The query range starts at query_start and must fit within the KV sequence.
    The result has the same shape as query.
    """
    if (
        query.ndim != 3
        or key.ndim != 3
        or key.shape != value.shape
        or query.size(-1) != key.size(-1)
        or (key.device, value.device) != (query.device, query.device)
    ):
        raise ValueError("indexed attention requires compatible TND query, key and value tensors")
    query_length, query_heads, head_dim = query.shape
    key_length, kv_heads, _ = key.shape
    if not kv_heads or not query_heads or query_heads % kv_heads:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if (
        region_ids.ndim != 3
        or region_ids.shape[:2] != (kv_heads, query_length)
        or region_ids.dtype not in (torch.int32, torch.int64)
        or region_ids.device != query.device
    ):
        raise ValueError("region_ids must be an integer [KV heads, query tokens, capacity] tensor on the query device")
    if region_size < 1 or not 0 <= query_start <= key_length - query_length:
        raise ValueError("region_size must be positive and the query range must fit within the KV sequence")
    region_count = (key_length + region_size - 1) // region_size
    if region_ids.device.type == "cpu" and ((region_ids < -1) | (region_ids >= region_count)).any():
        raise ValueError("region_ids must be -1 or within the KV region range")
    key_positions = torch.arange(key_length, device=query.device)
    query_positions = key_positions[query_start : query_start + query_length]
    # Bucket zero is reserved for padding and has no corresponding key tokens.
    indices = region_ids.to(torch.int64) + 1
    current_regions = query_positions.div(region_size, rounding_mode="floor") + 1
    blocked_regions = torch.ones(
        (kv_heads, query_length, region_count + 1),
        device=query.device,
        dtype=torch.bool,
    )
    blocked_regions.scatter_(-1, indices, False)
    blocked_regions.scatter_(
        -1,
        current_regions.view(1, -1, 1).expand(kv_heads, -1, -1),
        False,
    )
    key_regions = key_positions.div(region_size, rounding_mode="floor") + 1
    blocked = blocked_regions.index_select(-1, key_regions)
    blocked.logical_or_(key_positions[None, :] > query_positions[:, None])

    # Treat KV groups as batch entries so the mask broadcasts over query heads.
    grouped_query = query.transpose(0, 1).reshape(
        kv_heads,
        query_heads // kv_heads,
        query_length,
        head_dim,
    )
    output = step5_flash_attention(
        grouped_query,
        key.transpose(0, 1).unsqueeze(1),
        value.transpose(0, 1).unsqueeze(1),
        scale,
        blocked_mask=blocked.unsqueeze(1),
    )
    return output.reshape(query_heads, query_length, head_dim).transpose(0, 1)


def _supports_gbsa_heads(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Check both batched and single-sample Step5 head shards."""
    groups = key.size(-2)
    return groups in (1, 2, 4) and key.size(-1) == 192 and query.shape[-2:] == (16 * groups, 192)


def _gbsa_sparse_tail(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    sparse_counts: torch.Tensor,
) -> torch.Tensor:
    """Run the Step5 sparse query window against its visible KV prefix."""
    query_length = query.shape[0]
    kv_heads = key.size(1)
    if (
        sparse_indices.device != query.device
        or sparse_indices.dtype != torch.int32
        or sparse_indices.shape != (kv_heads, query_length, 513)
    ):
        raise ValueError("sparse_indices must be int32[kv_heads, query_length, 513] on the query device")
    if (
        sparse_counts.dtype != torch.int32
        or sparse_counts.device != query.device
        or sparse_counts.shape != (kv_heads, query_length)
    ):
        raise ValueError("GBSA sparse_counts must be int32[kv_heads, query_length] on the query device")
    return _gbsa_attention(query, key, value, sparse_indices, sparse_counts)


class Step5SparseAttentionMixin:
    """Step5 sparse prefix/tail execution without additional parameter owners."""

    def _gbsa_sparse_tail_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_z: torch.Tensor,
        index_weights: torch.Tensor,
        valid_lengths: list[int],
        output: torch.Tensor,
        summary_for_batch: Callable[[int], torch.Tensor] | None = None,
        indexed_fa_max_length: int = 0,
    ) -> None:
        """Select sparse tail regions and run indexed FA or GBSA per query chunk."""
        sparse = self.config.sparse_config
        region_size = sparse.region_block_size
        prefix_length = (sparse.topk + 1) * region_size
        kv_heads = key.size(2)
        selection_chunk_size = self.config.dsa_aux_query_chunk_size
        use_indexer_region_score = self.config.ops.get("select_indexer_regions") == "ascendc"
        for batch_index, valid_length in enumerate(valid_lengths):
            if valid_length <= prefix_length:
                continue
            summaries = (
                summary_for_batch(batch_index)
                if summary_for_batch is not None
                else self._region_summaries(
                    index_k[batch_index, :valid_length, 0],
                    index_z[batch_index, :valid_length, 0],
                    region_size,
                )
            )
            use_indexed_fa = valid_length <= indexed_fa_max_length
            chunk_size = self.config.gbsa_query_chunk_size or valid_length - prefix_length
            if use_indexed_fa:
                chunk_size = min(chunk_size, _INDEXED_FA_QUERY_CHUNK_SIZE)
            for start in range(prefix_length, valid_length, chunk_size):
                end = min(start + chunk_size, valid_length)
                query_count = end - start
                indexer_chunk_size = selection_chunk_size or query_count
                split_selection = indexer_chunk_size < query_count
                if split_selection:
                    sparse_indices = torch.empty(
                        (kv_heads, query_count, sparse.topk + 1),
                        dtype=torch.int32,
                        device=query.device,
                    )
                    sparse_counts = torch.empty(
                        (kv_heads, query_count),
                        dtype=torch.int32,
                        device=query.device,
                    )
                for indexer_start in range(start, end, indexer_chunk_size):
                    indexer_end = min(indexer_start + indexer_chunk_size, end)
                    selected, counts = _step5_gbsa_select_long_tail_regions(
                        index_q[batch_index, indexer_start:indexer_end],
                        summaries,
                        index_weights[batch_index, indexer_start:indexer_end],
                        indexer_start,
                        region_size,
                        sparse.topk,
                        use_indexer_region_score=use_indexer_region_score,
                    )
                    if split_selection:
                        local = slice(indexer_start - start, indexer_end - start)
                        sparse_indices[:, local] = selected
                        sparse_counts[:, local] = counts
                    else:
                        sparse_indices, sparse_counts = selected, counts
                q = query[batch_index, start:end]
                k = key[batch_index, :end]
                v = value[batch_index, :end]
                if use_indexed_fa:
                    args = (q, k, v, sparse_indices, start, region_size, self.scaling)
                    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                        # Save compact IDs and rebuild the dense chunk mask for backward.
                        tail = checkpoint(
                            _indexed_sparse_attention_mask, *args, use_reentrant=False, preserve_rng_state=False
                        )
                    else:
                        tail = _indexed_sparse_attention_mask(*args)
                else:
                    tail = _gbsa_sparse_tail(q, k, v, sparse_indices, sparse_counts)
                output[batch_index, start:end] = tail

    def _sparse_attention(
        self,
        hidden_states: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_metadata: _Step5AttentionMetadata | None = None,
    ) -> torch.Tensor:
        sparse = self.config.sparse_config
        batch_size = query.shape[0]
        sequence_length = query.shape[1]
        valid_lengths = (
            attention_metadata.valid_lengths
            if attention_metadata is not None
            else [int(attention_mask[batch_index].sum().item()) for batch_index in range(batch_size)]
        )
        region_size = sparse.region_block_size
        prefix_limit = (sparse.topk + 1) * region_size
        all_regions_selected = all(
            ((valid_length - 1) // region_size if valid_length else 0) <= sparse.topk for valid_length in valid_lengths
        )
        if not self.config.enable_dsa_aux_loss and self.config.use_dsa_all_select_fast_path and all_regions_selected:
            if isinstance(attention_metadata, _ShardMetadata):
                attention_metadata = attention_metadata.full
                position_ids = attention_metadata.position_ids
            return self._all_select_attention(query, key, value, position_ids, attention_mask, attention_metadata)

        with torch.set_grad_enabled(torch.is_grad_enabled() and self.config.enable_dsa_aux_loss):
            index_q, index_k, index_z, index_weights = self._indexer_projections(
                hidden_states, position_ids, attention_metadata
            )
            if isinstance(attention_metadata, _ShardMetadata):
                # Indexer RoPE uses local positions. K and Z are shared by all head groups.
                group = attention_metadata.ulysses_group
                index_q = ulysses_all_to_all(index_q, group)
                index_k = kv_all_gather_forward_reduce_scatter_backward(index_k, group)
                index_z = kv_all_gather_forward_reduce_scatter_backward(index_z, group)
                index_weights = ulysses_all_to_all(index_weights, group)
        if isinstance(attention_metadata, _ShardMetadata):
            attention_metadata = attention_metadata.full
            position_ids = attention_metadata.position_ids
        kv_heads = key.size(2)
        index_heads_per_group = index_q.shape[2] // kv_heads
        auxiliary_losses = []
        # A forward-local cache preserves the differentiable summary for the
        # auxiliary loss while letting discrete selection reuse its values.
        # Never retain activations across forward/recompute invocations.
        summary_cache: dict[int, torch.Tensor] = {}

        def summary_for_batch(batch_index: int) -> torch.Tensor:
            if batch_index not in summary_cache:
                valid_length = valid_lengths[batch_index]
                with torch.set_grad_enabled(torch.is_grad_enabled() and self.config.enable_dsa_aux_loss):
                    summary_cache[batch_index] = self._region_summaries(
                        index_k[batch_index, :valid_length, 0],
                        index_z[batch_index, :valid_length, 0],
                        region_size,
                    )
            return summary_cache[batch_index]

        use_gbsa_tail = (
            self.config.ops.get("block_sparse_attention_tnd") == "ascendc"
            and query.device.type == "npu"
            and key.device == value.device == query.device
            and query.dtype in (torch.bfloat16, torch.float16)
            and key.dtype == value.dtype == query.dtype
            and attention_mask.shape == (batch_size, sequence_length)
            and _supports_gbsa_heads(query, key)
            and key.shape[:2] == (batch_size, sequence_length)
            and value.shape == key.shape
            and region_size == 8
            and sparse.topk == 512
        )
        if use_gbsa_tail and any(valid_length != sequence_length for valid_length in valid_lengths):
            # GBSA packs each sample's valid prefix and requires right padding.
            if attention_metadata is not None:
                use_gbsa_tail = attention_metadata.right_padded
            else:
                expected_mask = (
                    torch.arange(sequence_length, device=attention_mask.device)[None, :]
                    < torch.tensor(valid_lengths, device=attention_mask.device)[:, None]
                )
                use_gbsa_tail = torch.equal(attention_mask.bool(), expected_mask)
        # A single packed GBSA call can represent a batch only when every
        # sample has a sparse tail. If one sample ends at the
        # all-selected boundary, packing the whole sequence would make that
        # sample's prefix run through GBSA while the equivalent single-sample
        # path uses the dense/fused prefix implementation.  Besides being an
        # unnecessary GBSA call for that sample, the two backward paths have
        # slightly different accumulation order and can fail the batched vs.
        # single-sample gradient parity check.  Keep the per-sample path for
        # mixed tail/no-tail batches; homogeneous long-tail batches still use
        # one batched GBSA call.
        use_batched_gbsa_tail = (
            use_gbsa_tail
            and batch_size > 1
            and self.config.gbsa_query_chunk_size == 0
            and all(valid_length > prefix_limit for valid_length in valid_lengths)
        )
        indexed_fa_max_length = self.config.indexed_sparse_attention_mask_max_seq_len if use_gbsa_tail else 0
        if (
            indexed_fa_max_length
            and attention_metadata is not None
            and attention_metadata.canonical_positions
            and attention_metadata.right_padded
            and self.sliding_window is None
        ):
            if self.config.enable_dsa_aux_loss:
                self.aux_loss = self._vectorized_auxiliary_loss(
                    index_q,
                    index_k,
                    index_z,
                    index_weights,
                    query,
                    key,
                    valid_lengths,
                    summary_for_batch,
                )
                if self.aux_loss is None:
                    self.aux_loss = hidden_states.sum() * 0.0

            if attention_metadata.no_padding and sequence_length <= prefix_limit:
                return step5_flash_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    self.scaling,
                ).transpose(1, 2)

            output = torch.zeros_like(query)
            for batch_index, valid_length in enumerate(valid_lengths):
                prefix_length = min(valid_length, prefix_limit)
                if prefix_length:
                    prefix = slice(0, prefix_length)
                    sample = slice(batch_index, batch_index + 1)
                    output[batch_index, prefix] = step5_flash_attention(
                        query[sample, prefix].transpose(1, 2),
                        key[sample, prefix].transpose(1, 2),
                        value[sample, prefix].transpose(1, 2),
                        self.scaling,
                    )[0].transpose(0, 1)
            self._gbsa_sparse_tail_attention(
                query,
                key,
                value,
                index_q,
                index_k,
                index_z,
                index_weights,
                valid_lengths,
                output,
                summary_for_batch,
                indexed_fa_max_length,
            )
            return output

        region_offsets = torch.arange(region_size, device=query.device, dtype=torch.long)
        if self.config.use_dsa_all_select_fast_path and all_regions_selected:
            if self.config.enable_dsa_aux_loss:
                if self.config.use_dsa_vectorized_aux_loss:
                    self.aux_loss = self._vectorized_auxiliary_loss(
                        index_q,
                        index_k,
                        index_z,
                        index_weights,
                        query,
                        key,
                        valid_lengths,
                        summary_for_batch,
                    )
                else:
                    self.aux_loss = self._eager_auxiliary_loss(
                        index_q,
                        index_k,
                        index_z,
                        index_weights,
                        query,
                        key,
                        valid_lengths,
                    )
                if self.aux_loss is None:
                    self.aux_loss = hidden_states.sum() * 0.0
            return self._all_select_attention(query, key, value, position_ids, attention_mask)

        output = torch.zeros_like(query)
        # Once the first query exceeds TopK, only the suffix needs genuine
        # sparse selection.  Keep the all-selected causal prefix on the dense
        # (and optionally fused) path instead of making the whole layer fall
        # back to the per-query/per-group implementation.  For TopK=512 and
        # region_size=8 this turns the 4105-token boundary case into one sparse
        # tail query rather than 4105 eager queries.
        hybrid_prefix_lengths = [0] * batch_size
        auxiliary_loss_precomputed = False
        if self.config.use_dsa_hybrid_prefix_fast_path:
            hybrid_prefix_lengths = [min(valid_length, prefix_limit) for valid_length in valid_lengths]
            max_prefix_length = max(hybrid_prefix_lengths, default=0)
            has_sparse_tail = any(
                prefix_length < valid_length
                for prefix_length, valid_length in zip(hybrid_prefix_lengths, valid_lengths)
            )
            if max_prefix_length and has_sparse_tail:
                if self.config.enable_dsa_aux_loss:
                    self.aux_loss = self._vectorized_auxiliary_loss(
                        index_q,
                        index_k,
                        index_z,
                        index_weights,
                        query,
                        key,
                        valid_lengths,
                        summary_for_batch,
                    )
                    if self.aux_loss is None:
                        self.aux_loss = hidden_states.sum() * 0.0
                if not use_batched_gbsa_tail:
                    prefix = slice(0, max_prefix_length)
                    prefix_attention_mask = attention_mask[..., prefix]
                    if attention_mask.dim() == 4:
                        prefix_attention_mask = prefix_attention_mask[..., prefix, :]
                    prefix_output = self._all_select_attention(
                        query[:, prefix],
                        key[:, prefix],
                        value[:, prefix],
                        position_ids[:, prefix],
                        prefix_attention_mask,
                    )
                    output[:, prefix] = prefix_output
                auxiliary_loss_precomputed = True

        if use_gbsa_tail:
            if not auxiliary_loss_precomputed or any(
                prefix_length != min(valid_length, prefix_limit)
                for prefix_length, valid_length in zip(hybrid_prefix_lengths, valid_lengths)
            ):
                raise RuntimeError(f"GBSA sparse tail requires the {prefix_limit}-token hybrid prefix")
            if use_batched_gbsa_tail and all(valid_lengths):
                use_indexer_region_score = self.config.ops.get("select_indexer_regions") == "ascendc"
                sample_indices = []
                sample_counts = []
                for batch_index, valid_length in enumerate(valid_lengths):
                    prefix_length = min(valid_length, prefix_limit)
                    prefix_indices, prefix_counts = _step5_gbsa_all_select_prefix_indices(
                        prefix_length,
                        kv_heads,
                        region_size,
                        sparse.topk,
                        query.device,
                    )
                    current_indices = torch.full(
                        (kv_heads, valid_length, sparse.topk + 1),
                        -1,
                        dtype=torch.int32,
                        device=query.device,
                    )
                    current_counts = torch.zeros((kv_heads, valid_length), dtype=torch.int32, device=query.device)
                    current_indices[:, :prefix_length] = prefix_indices
                    current_counts[:, :prefix_length] = prefix_counts
                    if prefix_length < valid_length:
                        summaries = summary_for_batch(batch_index)
                        selection_stride = self.config.dsa_aux_query_chunk_size or valid_length
                        for start in range(prefix_length, valid_length, selection_stride):
                            end = min(start + selection_stride, valid_length)
                            selected, counts = _step5_gbsa_select_long_tail_regions(
                                index_q[batch_index, start:end],
                                summaries,
                                index_weights[batch_index, start:end],
                                start,
                                region_size,
                                sparse.topk,
                                use_indexer_region_score=use_indexer_region_score,
                            )
                            current_indices[:, start:end] = selected
                            current_counts[:, start:end] = counts
                    sample_indices.append(current_indices)
                    sample_counts.append(current_counts)
                return _packed_gbsa_attention(query, key, value, sample_indices, sample_counts, valid_lengths)

            self._gbsa_sparse_tail_attention(
                query,
                key,
                value,
                index_q,
                index_k,
                index_z,
                index_weights,
                valid_lengths,
                output,
                summary_for_batch,
            )
            return output

        for batch_index, valid_length in enumerate(valid_lengths):
            summaries = summary_for_batch(batch_index)
            for query_index in range(hybrid_prefix_lengths[batch_index], valid_length):
                visible_regions = query_index // region_size
                current_start = visible_regions * region_size
                for group_index in range(kv_heads):
                    selected_regions = torch.empty(0, device=query.device, dtype=torch.long)
                    if visible_regions:
                        head_start = group_index * index_heads_per_group
                        head_end = head_start + index_heads_per_group
                        q_proxy = index_q[batch_index, query_index, head_start:head_end].float()
                        region_scores = torch.einsum("hd,rd->hr", q_proxy, summaries[:visible_regions].float()).relu()
                        head_weights = index_weights[batch_index, query_index, group_index].float()
                        region_scores = (region_scores * head_weights[:, None]).sum(dim=0)
                        if self.config.enable_dsa_aux_loss and not auxiliary_loss_precomputed:
                            history_key = key[
                                batch_index,
                                : visible_regions * region_size,
                                group_index,
                            ]
                            query_heads = query[
                                batch_index,
                                query_index,
                                group_index * self.heads_per_group : (group_index + 1) * self.heads_per_group,
                            ]
                            auxiliary_losses.append(
                                _region_auxiliary_loss(region_scores, query_heads, history_key, region_size)
                            )
                        count = min(sparse.topk, visible_regions)
                        if count < visible_regions:
                            selected_regions = region_scores.topk(count, sorted=False).indices.sort().values
                        else:
                            # Ranking all visible regions changes neither the selected token set nor
                            # the attention result. Avoid thousands of redundant topk launches for
                            # long sequences where all regions are visible.
                            selected_regions = torch.arange(visible_regions, device=query.device, dtype=torch.long)
                    history_indices = (selected_regions[:, None] * region_size + region_offsets[None, :]).reshape(-1)
                    current_indices = torch.arange(
                        current_start, query_index + 1, device=query.device, dtype=torch.long
                    )
                    # Keep sparse indices on the accelerator. ``Tensor.tolist()`` synchronizes and
                    # copies NPU data to the host once per query/group; activation-checkpoint
                    # recomputation made that path both fragile and prohibitively expensive.
                    indices = torch.cat((history_indices, current_indices))
                    query_heads = query[
                        batch_index,
                        query_index,
                        group_index * self.heads_per_group : (group_index + 1) * self.heads_per_group,
                    ]
                    selected_key = key[batch_index].index_select(0, indices)[:, group_index]
                    selected_value = value[batch_index].index_select(0, indices)[:, group_index]
                    scores = torch.einsum("hd,td->ht", query_heads, selected_key).float() * self.scaling
                    probabilities = torch.softmax(scores, dim=-1).to(selected_value.dtype)
                    output[
                        batch_index,
                        query_index,
                        group_index * self.heads_per_group : (group_index + 1) * self.heads_per_group,
                    ] = torch.einsum("ht,td->hd", probabilities, selected_value)
        if self.config.enable_dsa_aux_loss and not auxiliary_loss_precomputed:
            self.aux_loss = torch.stack(auxiliary_losses).mean() if auxiliary_losses else hidden_states.sum() * 0.0
        return output
