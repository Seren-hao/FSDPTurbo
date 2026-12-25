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

"""Backend-dispatched selected-support Indexer KL loss for BSND and packed TND inputs."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".indexer_kl_loss_eager", __package__)
import_optional_backend("indexer_kl_loss", "ascendc")


def indexer_kl_loss(
    query: torch.Tensor,
    key: torch.Tensor,
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    maximum: torch.Tensor,
    total: torch.Tensor,
    scale: float,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    *,
    actual_seq_qlen: list[int] | torch.Tensor | None = None,
    actual_seq_klen: list[int] | torch.Tensor | None = None,
    total_tokens: int | None = None,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return token-mean selected-support KL; only Indexer inputs receive gradients.

    Args:
        query: Detached teacher query tensor in BSND or packed TND layout.
        key: Detached teacher key latent tensor in BSND or packed TND layout.
        query_index: Trainable indexer query tensor.
        key_index: Trainable indexer key tensor.
        weights: Trainable per-head indexer weights.
        indices: Selected causal key indices padded with ``-1``.
        maximum: Main-attention softmax maximum statistics.
        total: Main-attention softmax denominator statistics.
        scale: Attention logit scale factor.
        query_rope: Detached teacher query RoPE tensor.
        key_rope: Detached teacher key RoPE tensor.
        actual_seq_qlen: Optional cumulative query document endpoints for TND mode.
        actual_seq_klen: Optional cumulative key document endpoints for TND mode.
        total_tokens: Optional global token denominator for TND normalization.
        query_mask: Optional boolean mask (True for valid query rows); masked rows
            contribute zero KL and zero Indexer gradients.

    Returns:
        Scalar mean selected-support KL loss tensor.
    """
    if (actual_seq_qlen is None) != (actual_seq_klen is None):
        raise ValueError("actual_seq_qlen and actual_seq_klen must both be set or both be None.")
    return dispatch_op(
        "indexer_kl_loss",
        query.detach(),
        key.detach(),
        query_index,
        key_index,
        weights,
        indices,
        maximum,
        total,
        scale,
        query_rope.detach(),
        key_rope.detach(),
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_klen=actual_seq_klen,
        total_tokens=total_tokens,
        query_mask=query_mask,
    )
