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

"""Step5 indexer projections, region selection and auxiliary-loss computation."""

from __future__ import annotations

from collections.abc import Callable
import torch
from fsdp_turbo.ops.csa_compress_regions import csa_compress_regions
from fsdp_turbo.ops.region_attention_logsumexp import region_attention_logsumexp
from fsdp_turbo.ops.select_indexer_regions import select_indexer_regions
from .runtime import _Step5AttentionMetadata, _apply_rope, _rope_factors_for_attention


def _region_auxiliary_loss(
    region_scores: torch.Tensor,
    query_heads: torch.Tensor,
    history_key: torch.Tensor,
    region_size: int,
) -> torch.Tensor:
    """Compute one region teacher loss while detaching its target distribution."""
    target_scores = torch.einsum("hd,td->ht", query_heads.float(), history_key.float())
    target_scores = target_scores.view(
        query_heads.shape[0],
        region_scores.shape[-1],
        region_size,
    ).logsumexp(dim=(0, 2))
    target_probabilities = torch.softmax(target_scores.detach(), dim=-1)
    return -(target_probabilities * torch.log_softmax(region_scores, dim=-1)).sum()


def _step5_gbsa_select_long_tail_regions(
    index_q: torch.Tensor,
    summaries: torch.Tensor,
    index_weights: torch.Tensor,
    chunk_start: int,
    region_size: int,
    topk: int,
    use_indexer_region_score: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-query GBSA indices without Python loops over query/KV heads.

    The index choice is discrete. Indexer gradients come from the separately
    computed auxiliary loss, matching the eager sparse-attention path.
    """
    query_count, index_heads, proxy_dim = index_q.shape
    kv_heads = index_weights.shape[1]
    heads_per_group = index_heads // kv_heads
    positions = torch.arange(chunk_start, chunk_start + query_count, device=index_q.device)
    visible_regions = torch.div(positions, region_size, rounding_mode="floor")
    if chunk_start // region_size <= topk:
        raise ValueError("GBSA long-tail selection requires a genuinely sparse query")
    with torch.no_grad():
        max_visible = (chunk_start + query_count - 1) // region_size
        selected = select_indexer_regions(
            index_q.reshape(query_count, kv_heads, heads_per_group, proxy_dim),
            index_weights,
            summaries[:max_visible],
            chunk_start,
            region_size,
            topk,
            force_eager=not use_indexer_region_score,
        )
        complete_current = (positions + 1).remainder(region_size).eq(0)
        current = visible_regions.to(torch.int32).view(1, query_count, 1)
        residual = torch.where(
            complete_current.view(1, query_count, 1),
            current,
            torch.full_like(current, -1),
        ).expand(kv_heads, -1, -1)
        counts = (topk + complete_current.to(torch.int32)).view(1, query_count).expand(kv_heads, -1).contiguous()
        return torch.cat((selected, residual), dim=-1), counts


def _step5_gbsa_all_select_prefix_indices(
    prefix_length: int,
    kv_heads: int,
    region_size: int,
    topk: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Represent the all-selected causal prefix as GBSA blocks.

    Complete historical regions occupy the first ``count`` slots. The
    current region is supplied by residual_block_mode=1, except at its final
    token, where the GBSA contract also lists it explicitly.
    """
    positions = torch.arange(prefix_length, device=device)
    visible = torch.div(positions, region_size, rounding_mode="floor")
    if prefix_length and (prefix_length - 1) // region_size > topk:
        raise ValueError("All-selected GBSA prefix exceeds topk")
    region_ids = torch.arange(topk + 1, device=device, dtype=torch.int32)
    complete = (positions + 1).remainder(region_size).eq(0)
    # GBSA reads only the first ``count`` slots. Put the completed current
    # region immediately after the historical regions, not in the last slot.
    valid = (region_ids[None, :] < visible[:, None]) | (complete[:, None] & (region_ids[None, :] == visible[:, None]))
    indices = region_ids[None, :].expand(prefix_length, -1).masked_fill(~valid, -1)
    counts = visible.to(torch.int32) + complete.to(torch.int32)
    return (
        indices.unsqueeze(0).expand(kv_heads, -1, -1).contiguous(),
        counts.unsqueeze(0).expand(kv_heads, -1).contiguous(),
    )


class Step5IndexerMixin:
    """Step5 indexer projections, region selection and auxiliary-loss computation."""

    def _indexer_projections(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_metadata: _Step5AttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sparse = self.config.sparse_config
        batch_size, sequence_length = hidden_states.shape[:2]
        index_heads = sparse.sparse_indexer_num_heads
        proxy = sparse.proxy_dim
        query = self.sparse_indexer_q(hidden_states).view(batch_size, sequence_length, index_heads, proxy)
        key = self.sparse_indexer_k(hidden_states).view(batch_size, sequence_length, 1, proxy)
        value = self.sparse_indexer_z(hidden_states).view(batch_size, sequence_length, 1, proxy)
        rotary_width = min(sparse.sparse_indexer_rope_dim, proxy) if sparse.sparse_indexer_use_rope else 0
        factors = (
            _rope_factors_for_attention(
                position_ids,
                rotary_width,
                self.rope_theta,
                query.device,
                attention_metadata,
            )
            if rotary_width >= 2
            else None
        )
        query = self.sparse_indexer_q_norm(query)
        key = self.sparse_indexer_k_norm(key.float()).to(query.dtype)
        query = _apply_rope(query, factors)
        key = _apply_rope(key, factors)
        weights = self.sparse_indexer_w(hidden_states.float()).view(
            batch_size, sequence_length, self.num_kv_heads, index_heads // self.num_kv_heads
        )
        weights = weights * (weights.shape[-1] ** -0.5)
        return query, key, value, weights

    def _region_summaries(self, key: torch.Tensor, value: torch.Tensor, region_size: int) -> torch.Tensor:
        if self.config.ops.get("csa_compress_regions") == "triton":
            return csa_compress_regions(key.unsqueeze(1), value.unsqueeze(1), region_size)[:, 0]
        regions = key.shape[0] // region_size
        shape = (regions, region_size, key.size(-1))
        keys = key[: regions * region_size].reshape(shape).float()
        values = value[: regions * region_size].reshape(shape).float()
        return (torch.softmax(values, dim=1) * keys).sum(dim=1)

    def _eager_auxiliary_loss(
        self,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_z: torch.Tensor,
        index_weights: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        valid_lengths: list[int],
    ) -> torch.Tensor | None:
        """Preserve the original per-query DSA auxiliary-loss reduction."""
        region_size = self.config.sparse_config.region_block_size
        kv_heads = key.size(2)
        index_heads_per_group = index_q.shape[2] // kv_heads
        auxiliary_losses = []
        for batch_index, valid_length in enumerate(valid_lengths):
            summaries = self._region_summaries(
                index_k[batch_index, :valid_length, 0],
                index_z[batch_index, :valid_length, 0],
                region_size,
            )
            for query_index in range(region_size, valid_length):
                visible_regions = query_index // region_size
                for group_index in range(kv_heads):
                    head_start = group_index * index_heads_per_group
                    head_end = head_start + index_heads_per_group
                    q_proxy = index_q[batch_index, query_index, head_start:head_end].float()
                    region_scores = torch.einsum("hd,rd->hr", q_proxy, summaries[:visible_regions].float()).relu()
                    head_weights = index_weights[batch_index, query_index, group_index].float()
                    region_scores = (region_scores * head_weights[:, None]).sum(dim=0)
                    history_key = key[batch_index, : visible_regions * region_size, group_index]
                    query_heads = query[
                        batch_index,
                        query_index,
                        group_index * self.heads_per_group : (group_index + 1) * self.heads_per_group,
                    ]
                    auxiliary_losses.append(
                        _region_auxiliary_loss(region_scores, query_heads, history_key, region_size)
                    )
        if not auxiliary_losses:
            return None
        return torch.stack(auxiliary_losses).mean()

    def _vectorized_auxiliary_loss(
        self,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_z: torch.Tensor,
        index_weights: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        valid_lengths: list[int],
        summary_for_batch: Callable[[int], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Batch DSA score/loss work while bounding temporary target tensors.

        The target distribution is detached in the released training formula,
        so it is evaluated under no_grad. The differentiable indexer score keeps
        gradients for index_q, compressed index_k/index_z and index_weights.
        """
        sparse = self.config.sparse_config
        region_size = sparse.region_block_size
        kv_heads = key.size(2)
        index_heads_per_group = index_q.shape[2] // kv_heads
        loss_sum = None
        loss_count = 0

        for batch_index, valid_length in enumerate(valid_lengths):
            regions = valid_length // region_size
            if regions == 0:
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
            proxy_queries = index_q[batch_index, :valid_length].view(
                valid_length,
                kv_heads,
                index_heads_per_group,
                index_q.shape[-1],
            )
            main_queries = query[batch_index, :valid_length].view(
                valid_length,
                kv_heads,
                self.heads_per_group,
                self.head_dim,
            )
            region_keys = key[batch_index, : regions * region_size].view(
                regions,
                region_size,
                kv_heads,
                self.head_dim,
            )
            region_ids = torch.arange(regions, device=query.device)
            query_chunk = self.config.dsa_aux_query_chunk_size or valid_length

            for start in range(region_size, valid_length, query_chunk):
                stop = min(start + query_chunk, valid_length)
                positions = torch.arange(start, stop, device=query.device)
                visible_regions = torch.div(positions, region_size, rounding_mode="floor")
                visible = region_ids[None, :] < visible_regions[:, None]

                region_scores = torch.einsum(
                    "cghd,rd->cghr",
                    proxy_queries[start:stop].float(),
                    summaries.float(),
                ).relu()
                weights = index_weights[batch_index, start:stop].float()
                region_scores = (region_scores * weights[..., None]).sum(dim=2)
                region_scores = region_scores.masked_fill(~visible[:, None, :], float("-inf"))

                with torch.no_grad():
                    target_scores = region_attention_logsumexp(main_queries[start:stop], region_keys, start)
                    target_probabilities = torch.softmax(target_scores, dim=-1)

                log_probabilities = torch.log_softmax(region_scores, dim=-1)
                # Avoid 0 * -inf in causally invisible columns.
                log_probabilities = torch.where(visible[:, None, :], log_probabilities, 0.0)
                losses = -(target_probabilities * log_probabilities).sum(dim=-1)
                chunk_loss = losses.sum()
                loss_sum = chunk_loss if loss_sum is None else loss_sum + chunk_loss
                loss_count += losses.numel()

        if loss_count == 0:
            return None
        return loss_sum / loss_count
