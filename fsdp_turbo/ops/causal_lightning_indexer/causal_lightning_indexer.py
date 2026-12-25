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

"""Backend-dispatched causal top-k Lightning Indexer for BSND and packed TND inputs."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".causal_lightning_indexer_eager", __package__)
import_optional_backend("causal_lightning_indexer", "ascendc")


def causal_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    actual_seq_lengths_query: torch.Tensor | None = None,
    actual_seq_lengths_key: torch.Tensor | None = None,
    use_flashinfer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select causal top-k key indices for BSND or asymmetric packed-TND inputs.

    Args:
        query: Indexer queries shaped ``[B, S, H, D]`` (BSND) or ``[T_q, H, D]`` (TND).
        key: Shared indexer keys shaped ``[B, K, 1, D]`` (BSND) or ``[T_k, 1, D]`` (TND).
        weights: Per-head score weights shaped ``[B, S, H]`` (BSND) or ``[T_q, H]`` (TND).
        topk: Maximum number of causal keys selected per query token.
        actual_seq_lengths_query: Optional cumulative query document endpoints for TND mode.
        actual_seq_lengths_key: Optional cumulative key document endpoints for TND mode.
        use_flashinfer: When True on BSND NPU inputs, use ``flashinfer.glm_v5.lightning_indexer``.

    Returns:
        Tuple ``(indices, scores)`` where ``indices`` is ``int32`` with ``-1`` padding and
        ``scores`` is ``None`` when the kernel omits values.
    """
    if (actual_seq_lengths_query is None) != (actual_seq_lengths_key is None):
        raise ValueError("actual_seq_lengths_query and actual_seq_lengths_key must both be set or both be None.")
    return dispatch_op(
        "causal_lightning_indexer",
        query,
        key,
        weights,
        topk,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        use_flashinfer=use_flashinfer,
    )
