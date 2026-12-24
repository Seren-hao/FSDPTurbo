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
"""Device-dispatched GLM53/GLM54 token selection, sparse attention, and sparse Indexer KL."""

import torch

from fsdp_turbo.ops.registry import dispatch_op


def lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BSK indices/scores for equal-length causal BSND training inputs."""
    return dispatch_op("glm_lightning_indexer", query, key, weights, topk, device_type=query.device.type)


def lightning_indexer_catlass(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BSK indices using the flashinfer.glm_v5 LightningIndexer on Ascend NPU."""
    return dispatch_op("glm_lightning_indexer_catlass", query, key, weights, topk, device_type=query.device.type)


def sparse_flash_attention_catlass(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute absorbed MLA sparse attention via flashinfer.glm_v5 CATLASS SFA/SFAG."""
    return dispatch_op(
        "glm_sparse_flash_attention_catlass",
        query,
        key,
        query_rope,
        key_rope,
        sparse_indices,
        scale,
        device_type=query.device.type,
    )


def sparse_flash_mla_catlass(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    cmp_ratio: int = 1,
) -> torch.Tensor:
    """Compute absorbed dual-bank GLM54 MLA sparse attention via flashinfer.glm_v5 SMLA/SMLAG."""
    return dispatch_op(
        "glm_sparse_flash_mla_catlass",
        query,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        query_rope,
        ori_key_rope,
        cmp_key_rope,
        scale,
        cmp_ratio,
        device_type=query.device.type,
    )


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
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return token-mean selected-support KL; only Indexer inputs receive gradients.

    Attention teacher inputs are detached. NPU uses the original fused kernel
    with its complete four-output result so checkpoint OpReplay can cache it.
    When ``query_mask`` (shape ``[B, S]``, True for valid tokens) is supplied,
    masked-out query rows contribute zero KL and zero Indexer gradients.
    """
    return dispatch_op(
        "glm_indexer_kl_loss",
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
        query_mask,
        device_type=query.device.type,
    )


class _AttachIndexerLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, loss, backward_scale):
        ctx.save_for_backward(loss)
        ctx.backward_scale = backward_scale
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (loss,) = ctx.saved_tensors
        return output_gradient, torch.ones_like(loss) * ctx.backward_scale, None


def attach_indexer_loss(output: torch.Tensor, loss: torch.Tensor, backward_scale: float) -> torch.Tensor:
    """Attach the KL gradient without changing attention values or main-loss normalization."""
    return _AttachIndexerLoss.apply(output, loss, backward_scale)


def lightning_indexer_tnd(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return [T_q, topk] document-local causal top-k indices for packed TND inputs."""
    return dispatch_op(
        "glm_lightning_indexer_tnd",
        query,
        key,
        weights,
        topk,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        device_type=query.device.type,
    )


def sparse_flash_attention_tnd(
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale: float,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute absorbed MLA sparse attention for packed TND inputs (supports asymmetric Q/KV lengths)."""
    return dispatch_op(
        "glm_sparse_flash_attention_tnd",
        query,
        key,
        query_rope,
        key_rope,
        sparse_indices,
        scale,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        device_type=query.device.type,
    )


def sparse_flash_mla_tnd_op(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_ori_kv: torch.Tensor,
    cu_seqlens_cmp_kv: torch.Tensor,
    cmp_ratio: int = 1,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
) -> torch.Tensor:
    """Compute absorbed dual-bank GLM54 MLA sparse attention for packed TND inputs."""
    return dispatch_op(
        "glm_sparse_flash_mla_tnd",
        query,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        query_rope,
        ori_key_rope,
        cmp_key_rope,
        scale,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        cmp_ratio,
        ori_win_left,
        ori_win_right,
        device_type=query.device.type,
    )


def indexer_kl_loss_tnd(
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
    actual_seq_qlen: list[int] | torch.Tensor,
    actual_seq_klen: list[int] | torch.Tensor,
    total_tokens: int | None = None,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return selected-support Indexer KL normalized by ``total_tokens`` for packed TND inputs.

    When ``query_mask`` (shape ``[T_q]``, True for valid tokens) is supplied, masked-out
    trailing padding query rows contribute zero KL and zero Indexer gradients.
    """
    return dispatch_op(
        "glm_indexer_kl_loss_tnd",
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
        actual_seq_qlen,
        actual_seq_klen,
        total_tokens,
        query_mask,
        device_type=query.device.type,
    )
