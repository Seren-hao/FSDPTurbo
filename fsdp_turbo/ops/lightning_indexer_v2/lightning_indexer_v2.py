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

"""Backend-dispatched interface for compressed-key Lightning Indexer V2."""

import torch
from fsdp_turbo.ops.registry import dispatch_op
from fsdp_turbo.utils.model import PackedAttentionMetadata

from . import lightning_indexer_v2_eager  # noqa: F401

try:
    from . import lightning_indexer_v2_ascendc  # noqa: F401
except ImportError:
    pass


def lightning_indexer_v2(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    layout: str = "BSND",
    tnd: PackedAttentionMetadata | None = None,
    kv_sequence_length: int | None = None,
    index_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    query_start: int | None = None,
    reference_decode: bool = False,
    reference_segment: bool = False,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    score_dtype: torch.dtype | None = torch.bfloat16,
    selection_tiles: tuple[int, int] | None = None,
    sort_by_position: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select CSA keys, optionally generating candidates for subsequent layers.

    TND uses Q[T,H,D], KV[Tcmp,D], W[T,H] and returns document-local int32[T,topk].
    Q[B,S,H,D], KV[B,K,D], W[B,S,H] produce int32[B,S,topk] with -1
    padding. With candidate_topk_blocks > 0, return a tuple with candidate
    IDs/lengths [B*S,1,C]/[B*S,1]. Otherwise retain the original tensor return.
    Weights include score scaling. query_start locates Q in its document;
    index_offset shifts valid output indices only. Selection has no gradient.
    score_dtype optionally casts Q/K before scoring. selection_tiles gives
    eager query/key tile sizes; native implementations manage their own tiling.
    Non-stable eager selection retains full-key TopK to preserve legacy ties;
    ordinary CSA retains 128-query tiles, other non-stable paths are untiled.
    sort_by_position controls eager output order; native order is preserved.
    reference_decode preserves legacy non-CP eager decode selection semantics.
    reference_segment keeps eager segment TopK ties and visibility filtering
    while retaining the query_start causal offset; it disables score tiling.
    kv_sequence_length optionally supplies the uncompressed KV prefix length;
    Q must be its contiguous suffix and query_start, if supplied, must agree.
    """
    if layout not in ("BSND", "TND"):
        raise NotImplementedError("Compressed-key selection supports BSND and TND")
    if (layout == "TND") != (tnd is not None):
        raise ValueError("TND layout requires packed metadata, which BSND does not accept")
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be non-negative and compress_ratio positive")
    if tnd is not None:
        has_custom_bounds = (
            kv_sequence_length is not None or query_start is not None or index_offset or attention_mask is not None
        )
        use_reference = reference_decode or reference_segment
        if (
            has_custom_bounds
            or use_reference
            or candidate_topk_blocks > 0
            or sort_by_position
            or selection_tiles is not None
        ):
            raise NotImplementedError("TND supports document-local causal CSA selection only")
        packed = tnd.compressed(compress_ratio)
        invalid_query_shape = query.ndim != 3 or query.shape[0] != tnd.total_q or weights.shape != query.shape[:2]
        if (
            invalid_query_shape
            or compressed_kv.shape != (packed.total, query.shape[-1])
            or query.device != tnd.q.device
            or topk > packed.maximum
        ):
            raise ValueError("TND query, compressed KV, weights or topk disagree with the packed boundaries")
        if not topk:
            return query.new_empty((tnd.total_q, 0), dtype=torch.int32)
    if kv_sequence_length is not None:
        if kv_sequence_length < query.shape[1] or kv_sequence_length // compress_ratio != compressed_kv.shape[1]:
            raise ValueError("Compressed keys must cover the KV prefix and Q must be its suffix")
        if query_start is not None and query_start != kv_sequence_length - query.shape[1]:
            raise ValueError("query_start must agree with the KV prefix length")
    return dispatch_op(
        "lightning_indexer_v2",
        query,
        compressed_kv,
        weights,
        topk,
        compress_ratio=compress_ratio,
        layout=layout,
        **({"tnd": tnd} if tnd is not None else {}),
        kv_sequence_length=kv_sequence_length,
        index_offset=index_offset,
        attention_mask=attention_mask,
        query_start=query_start,
        reference_decode=reference_decode,
        reference_segment=reference_segment,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        score_dtype=score_dtype,
        selection_tiles=selection_tiles,
        sort_by_position=sort_by_position,
    )
