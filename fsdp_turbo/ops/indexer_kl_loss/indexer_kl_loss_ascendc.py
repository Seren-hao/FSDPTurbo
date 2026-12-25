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

"""Ascend NPU implementation for indexer_kl_loss."""

import torch
import torch.nn.functional as F
import torch_npu

from fsdp_turbo.ops.registry import register_op

from .indexer_kl_loss_eager import indexer_kl_loss_eager


class _IndexerKLBsnd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        query_index,
        key_index,
        weights,
        indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        query_mask,
    ):
        slig_indices = indices
        q_mask = None
        if query_mask is not None:
            q_mask = query_mask.to(device=indices.device, dtype=torch.bool)
            slig_indices = indices.masked_fill(~q_mask.unsqueeze(-1), -1)
        grad_query, grad_key, grad_weights, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query,
            key,
            query_index,
            key_index,
            weights,
            slig_indices.unsqueeze(2).contiguous().to(torch.int32),
            maximum,
            total,
            scale_value=scale,
            query_rope=query_rope,
            key_rope=key_rope,
            actual_seq_qlen=None,
            actual_seq_klen=None,
            layout="BSND",
            sparse_mode=3,
            pre_tokens=1048576,
            next_tokens=0,
        )
        if q_mask is not None:
            grad_query = grad_query * q_mask[..., None, None].to(grad_query.dtype)
            grad_weights = grad_weights * q_mask[..., None].to(grad_weights.dtype)
        ctx.save_for_backward(grad_query, grad_key, grad_weights)
        return loss[0] if isinstance(loss, (list, tuple)) else loss

    @staticmethod
    def backward(ctx, loss_gradient):
        gradients = tuple(value * loss_gradient for value in ctx.saved_tensors)
        return (None, None, *gradients, None, None, None, None, None, None, None)


class _IndexerKLTnd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        query_index,
        key_index,
        weights,
        indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        actual_seq_qlen,
        actual_seq_klen,
        query_mask,
    ):
        slig_indices = indices.squeeze(1) if indices.ndim == 3 else indices
        valid_query_mask = None
        if query_mask is not None:
            valid_query_mask = query_mask.to(device=slig_indices.device, dtype=torch.bool)
            slig_indices = slig_indices.masked_fill(~valid_query_mask.unsqueeze(-1), -1)
        seq_q_ends = actual_seq_qlen.tolist() if isinstance(actual_seq_qlen, torch.Tensor) else list(actual_seq_qlen)
        seq_k_ends = actual_seq_klen.tolist() if isinstance(actual_seq_klen, torch.Tensor) else list(actual_seq_klen)
        grad_query, grad_key, grad_weights, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query.contiguous(),
            key.contiguous(),
            query_index.contiguous(),
            key_index.contiguous(),
            weights.contiguous(),
            slig_indices.unsqueeze(1).contiguous().to(torch.int32),
            maximum.contiguous(),
            total.contiguous(),
            scale_value=float(scale),
            query_rope=query_rope.contiguous(),
            key_rope=key_rope.contiguous(),
            actual_seq_qlen=seq_q_ends,
            actual_seq_klen=seq_k_ends,
            layout="TND",
            sparse_mode=3,
            pre_tokens=1048576,
            next_tokens=0,
        )
        if valid_query_mask is not None:
            grad_query = grad_query * valid_query_mask[:, None, None].to(grad_query.dtype)
            grad_weights = grad_weights * valid_query_mask[:, None].to(grad_weights.dtype)
        ctx.save_for_backward(grad_query, grad_key, grad_weights)
        return loss[0] if isinstance(loss, (list, tuple)) else loss

    @staticmethod
    def backward(ctx, loss_gradient):
        gradients = tuple(value * loss_gradient for value in ctx.saved_tensors)
        return (None, None, *gradients, None, None, None, None, None, None, None, None, None)


@register_op("indexer_kl_loss", "ascendc", devices=("npu",))
def indexer_kl_loss_ascendc(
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
    """Normalize fused Indexer KL by valid tokens, padding topK to a 1024-aligned NPU tile."""
    topk = indices.shape[-1]
    if actual_seq_qlen is not None and actual_seq_klen is not None:
        if total_tokens is not None:
            denom = int(total_tokens)
        elif query_mask is not None:
            denom = int(query_mask.to(dtype=torch.bool).sum().item())
        else:
            denom = int(query.shape[0])
        if topk <= 0 or topk > 8192 or query.shape[1] not in (32, 48, 64, 96, 128):
            return indexer_kl_loss_eager(
                query,
                key,
                query_index,
                key_index,
                weights,
                indices,
                maximum,
                total,
                scale,
                query_rope,
                key_rope,
                actual_seq_qlen=actual_seq_qlen,
                actual_seq_klen=actual_seq_klen,
                total_tokens=denom,
                query_mask=query_mask,
            )
        if query_mask is not None:
            q_mask = query_mask.to(device=query.device, dtype=torch.bool)
            n_valid = int(q_mask.sum().item())
            if n_valid == 0:
                return (query_index.sum() * 0.0 + key_index.sum() * 0.0 + weights.sum() * 0.0).to(torch.float32)
            if n_valid < int(q_mask.numel()) and bool(q_mask[:n_valid].all().item()):
                aq_list = (
                    actual_seq_qlen.tolist() if isinstance(actual_seq_qlen, torch.Tensor) else list(actual_seq_qlen)
                )
                ak_list = (
                    actual_seq_klen.tolist() if isinstance(actual_seq_klen, torch.Tensor) else list(actual_seq_klen)
                )
                if n_valid in aq_list:
                    cut = aq_list.index(n_valid)
                    aq_trim = aq_list[: cut + 1]
                    ak_trim = ak_list[: cut + 1]
                    k_valid = int(ak_trim[-1])
                    pad = (-topk) % 1024
                    idx_trim = indices[:n_valid]
                    padded_indices = F.pad(idx_trim, (0, pad), value=-1) if pad else idx_trim
                    # Slice maximum/total along the T dimension (NPU TND SFA returns [1, T, H] or [T, H, 1]).
                    t_dim_max = 1 if maximum.ndim >= 2 and maximum.shape[1] == query.shape[0] else 0
                    t_dim_tot = 1 if total.ndim >= 2 and total.shape[1] == query.shape[0] else 0
                    max_trim = maximum.narrow(t_dim_max, 0, n_valid).contiguous()
                    tot_trim = total.narrow(t_dim_tot, 0, n_valid).contiguous()
                    loss = _IndexerKLTnd.apply(
                        query[:n_valid],
                        key[:k_valid],
                        query_index[:n_valid],
                        key_index[:k_valid],
                        weights[:n_valid],
                        padded_indices,
                        max_trim,
                        tot_trim,
                        scale,
                        query_rope[:n_valid],
                        key_rope[:k_valid],
                        aq_trim,
                        ak_trim,
                        None,
                    )
                    return loss / max(1, denom)
        pad = (-topk) % 1024
        padded_indices = F.pad(indices, (0, pad), value=-1) if pad else indices
        loss = _IndexerKLTnd.apply(
            query,
            key,
            query_index,
            key_index,
            weights,
            padded_indices,
            maximum,
            total,
            scale,
            query_rope,
            key_rope,
            actual_seq_qlen,
            actual_seq_klen,
            query_mask,
        )
        return loss / max(1, denom)

    if topk <= 0 or topk > 8192 or query.shape[2] not in (32, 48, 64, 96, 128):
        return indexer_kl_loss_eager(
            query,
            key,
            query_index,
            key_index,
            weights,
            indices,
            maximum,
            total,
            scale,
            query_rope,
            key_rope,
            query_mask=query_mask,
        )
    pad = (-topk) % 1024
    padded_indices = F.pad(indices, (0, pad), value=-1) if pad else indices
    loss = _IndexerKLBsnd.apply(
        query,
        key,
        query_index,
        key_index,
        weights,
        padded_indices,
        maximum,
        total,
        scale,
        query_rope,
        key_rope,
        query_mask,
    )
    if query_mask is not None:
        denom_t = query_mask.to(device=loss.device, dtype=torch.bool).sum().clamp_min(1).to(loss.dtype)
        return loss / denom_t
    return loss / (query.shape[0] * query.shape[1])
