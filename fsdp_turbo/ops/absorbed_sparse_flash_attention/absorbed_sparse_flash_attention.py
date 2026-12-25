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

"""Backend-dispatched absorbed MLA sparse flash attention for BSND and packed TND inputs."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".absorbed_sparse_flash_attention_eager", __package__)
import_optional_backend("absorbed_sparse_flash_attention", "ascendc")


def absorbed_sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
    *,
    actual_seq_lengths_query: torch.Tensor | None = None,
    actual_seq_lengths_kv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute absorbed MLA sparse attention and softmax stats for BSND or packed TND inputs.

    Args:
        query: Absorbed query tensor shaped ``[B, S, H, R]`` (BSND) or ``[T_q, H, R]`` (TND).
        key: Shared latent KV tensor shaped ``[B, K, 1, R]`` (BSND) or ``[T_k, 1, R]`` (TND).
        query_rope: Query RoPE tensor shaped ``[B, S, H, D_r]`` or ``[T_q, H, D_r]``.
        key_rope: Shared key RoPE tensor shaped ``[B, K, 1, D_r]`` or ``[T_k, 1, D_r]``.
        sparse_indices: Selected key indices padded with ``-1``.
        scale: Attention logit scale factor.
        actual_seq_lengths_query: Optional cumulative query document endpoints for TND mode.
        actual_seq_lengths_kv: Optional cumulative KV document endpoints for TND mode.

    Returns:
        Tuple ``(output, softmax_max, softmax_sum)``.
    """
    if (actual_seq_lengths_query is None) != (actual_seq_lengths_kv is None):
        raise ValueError("actual_seq_lengths_query and actual_seq_lengths_kv must both be set or both be None.")
    return dispatch_op(
        "absorbed_sparse_flash_attention",
        query,
        key,
        query_rope,
        key_rope,
        sparse_indices,
        scale,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )
