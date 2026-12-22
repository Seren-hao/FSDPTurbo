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
"""Sparse attention over the indexer's selected keys, for MLA-absorb DSA.

Avoids the dense [B, 1, Q_S, KV_S] mask, whose construction at B=1 S=8192 costs
209.6 ms against 131 ms of FA. The operator requires the absorbed MLA layout:
qk_head_dim 512 (kv_lora_rank folded into the query, key is the shared latent;
kv_head_num 1 keeps sparse_indices at 67 MB instead of 4.3 GB), rope head dim
64, attention_mode 2, and sparse_block_size 1 for token-level indices. Index
order within a row is irrelevant, so indices pass through untouched.
"""

from functools import cache

import torch
import torch_npu

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.device import set_accelerator_compatible

try:
    from ._sink_triton import _sink_grad
except ImportError:
    _sink_grad = None

# Fixed by the operator, not by this model.
SFA_ROPE_DIM = 64
SFA_QK_HEAD_DIM = 512
SFA_SPARSE_BLOCK_SIZE = 1
SFA_ATTENTION_MODE = 2
# rightDownCausal: the causal triangle anchored at the bottom right.
SFA_SPARSE_MODE_CAUSAL = 3

_SFA = getattr(torch_npu, "npu_sparse_flash_attention", None)
_SFA_GRAD = getattr(torch_npu, "npu_sparse_flash_attention_grad", None)
_HAS_TORCH_NPU_SFA = _SFA is not None and _SFA_GRAD is not None
_SFA_OP = getattr(torch.ops.npu, "npu_sparse_flash_attention", None)
_HAS_NATIVE_SINKS = _SFA_OP is not None and any(arg.name == "sinks" for arg in _SFA_OP.default._schema.arguments)


@cache
def _supports_native_sinks(device):
    # The operator schema is shared across devices, including A2/A3 without native sinks.
    if not _HAS_NATIVE_SINKS:
        return False
    if not hasattr(torch.accelerator, "get_device_name"):
        set_accelerator_compatible()
    return torch.accelerator.get_device_name(device).startswith(("Ascend350", "Ascend950", "Ascend960"))


def _squeeze_softmax_stat(stat):
    """Normalize the singleton KV-head axis of 4-D softmax statistics."""
    if stat.dim() != 4:
        return stat
    return stat.squeeze(1) if stat.shape[1] == 1 else stat.squeeze(2)


def _make_rope_pair(query, key, rope_head_dim, query_rope=None, key_rope=None):
    """Return (query_rope, key_rope) for the operator: pass real rope through,
    zero-fill a model without rope, and reject an unsupported rope width instead
    of silently dropping it.
    """
    if rope_head_dim == 0:
        return (
            query.new_zeros((*query.shape[:-1], SFA_ROPE_DIM)),
            key.new_zeros((*key.shape[:-1], SFA_ROPE_DIM)),
        )
    if query_rope is None or key_rope is None:
        raise ValueError(f"rope_head_dim={rope_head_dim} but no rope tensors were given.")
    if query_rope.shape[-1] != SFA_ROPE_DIM or key_rope.shape[-1] != SFA_ROPE_DIM:
        raise NotImplementedError(
            f"npu_sparse_flash_attention requires rope head dim {SFA_ROPE_DIM}, got "
            f"query {query_rope.shape[-1]} / key {key_rope.shape[-1]}."
        )
    return query_rope.contiguous(), key_rope.contiguous()


class _SparseFlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        sparse_indices,
        query_rope,
        key_rope,
        scale,
        actual_seq_qlen,
        actual_seq_kvlen,
        sparse_mode,
        layout,
        return_softmax_stats,
        fuse_sinks,
        sinks,
    ):
        native = fuse_sinks and sinks is not None and _supports_native_sinks(query.device)
        logits = sinks.float().contiguous() if native else None
        out, softmax_max, softmax_sum, *_ = _SFA(
            query,
            key,
            value,
            sparse_indices=sparse_indices,
            block_table=None,
            actual_seq_lengths_query=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_kvlen,
            query_rope=query_rope,
            key_rope=key_rope,
            scale_value=float(scale),
            sparse_block_size=SFA_SPARSE_BLOCK_SIZE,
            layout_query=layout,
            layout_kv=layout,
            sparse_mode=int(sparse_mode),
            attention_mode=SFA_ATTENTION_MODE,
            return_softmax_lse=True,
            **({"sinks": logits} if native else {}),
        )
        ctx.native_sinks = native
        sink_state = logits
        if sinks is not None and not native:
            # Save the renormalized output and statistics for the vendor backward.
            # Scaling only the returned output would lose part of the Q/K gradient.
            logits = sinks.float().view(1, 1, -1)
            maximum = _squeeze_softmax_stat(softmax_max)
            denominator = _squeeze_softmax_stat(softmax_sum)
            joint_max = torch.maximum(maximum, logits)
            mass = denominator * torch.exp(maximum - joint_max)
            extra = torch.exp(logits - joint_max)
            joint_sum = mass + extra
            sink_state = extra / joint_sum
            out = out * (mass / joint_sum).to(out.dtype).unsqueeze(-1)
            softmax_max = joint_max.view_as(softmax_max)
            softmax_sum = joint_sum.view_as(softmax_sum)
        ctx.save_for_backward(
            query,
            key,
            value,
            sparse_indices,
            query_rope,
            key_rope,
            out,
            softmax_max,
            softmax_sum,
            sink_state,
        )
        ctx.scale = scale
        ctx.sparse_mode = sparse_mode
        ctx.actual_seq_qlen = actual_seq_qlen
        ctx.actual_seq_kvlen = actual_seq_kvlen
        ctx.layout = layout
        if return_softmax_stats:
            if layout == "BSND":
                maximum, denominator = (
                    _squeeze_softmax_stat(softmax_max),
                    _squeeze_softmax_stat(softmax_sum),
                )
            else:
                maximum, denominator = softmax_max.squeeze(0), softmax_sum.squeeze(0)
            ctx.mark_non_differentiable(maximum, denominator)
            return out, maximum, denominator
        return out

    @staticmethod
    def backward(ctx, d_out, *_stats_grads):
        (
            query,
            key,
            value,
            sparse_indices,
            query_rope,
            key_rope,
            out,
            softmax_max,
            softmax_sum,
            sink_state,
        ) = ctx.saved_tensors
        d_out = d_out.contiguous()
        dq, dk, dv, dq_rope, dk_rope, *_ = _SFA_GRAD(
            query,
            key,
            value,
            sparse_indices,
            d_out,
            out,
            softmax_max,
            softmax_sum,
            float(ctx.scale),
            SFA_SPARSE_BLOCK_SIZE,
            query_rope=query_rope,
            key_rope=key_rope,
            actual_seq_qlen=ctx.actual_seq_qlen,
            actual_seq_kvlen=ctx.actual_seq_kvlen,
            layout=ctx.layout,
            sparse_mode=int(ctx.sparse_mode),
            attention_mode=SFA_ATTENTION_MODE,
        )
        d_sinks = None
        if sink_state is not None and ctx.needs_input_grad[-1]:
            if (
                ctx.native_sinks
                and _sink_grad is not None
                and out.size(-1) == SFA_QK_HEAD_DIM
                and out.size(-2) % 8 == 0
                and all(tensor.is_contiguous() for tensor in (out, softmax_max, softmax_sum))
            ):
                d_sinks = _sink_grad(out, d_out, sink_state, softmax_max, softmax_sum)
            else:
                probability = sink_state
                if ctx.native_sinks:
                    maximum = _squeeze_softmax_stat(softmax_max)
                    probability = torch.exp(sink_state - maximum) / _squeeze_softmax_stat(softmax_sum)
                dot = (out.float() * d_out.float()).sum(-1)
                d_sinks = -(dot * probability).sum((0, 1))
        # One gradient per positional argument of apply(). The rope gradients are
        # dropped for a no-rope model because its rope tensors are constants.
        return (
            dq.to(query),
            dk.to(key),
            dv.to(value),
            None,
            dq_rope.to(query_rope),
            dk_rope.to(key_rope),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_sinks,
        )


@register_op("sparse_flash_attention", "ascendc", devices=("npu",))
def sparse_flash_attention_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    scale: float,
    rope_head_dim: int = 0,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sparse_mode: int = SFA_SPARSE_MODE_CAUSAL,
    *,
    cu_seqlens: torch.Tensor | None = None,
    return_softmax_stats: bool = False,
    query_offset: int | None = None,
    sinks: torch.Tensor | None = None,
    fuse_sinks: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention over the indexer's top-k keys, without a dense mask.

    query [B, S, N, kv_lora_rank] is absorbed; key/value [B, KV, 1, kv_lora_rank]
    are the shared latent; topk_indices [B, S, topk] uses -1 for unused slots.
    ``S <= KV`` is a KV-AllGather prefix aligned to the key end by
    ``sparse_mode=3``. int32 ``cu_seqlens`` switches query/key/rope/indices to
    TND, where each row's indices are local to its own sequence. The torch_npu
    grad kernel only tiles selected_block_count in 1024..8192 (steps of 1024).
    """
    if not _HAS_TORCH_NPU_SFA:
        raise RuntimeError(
            "The ascendc backend of sparse_flash_attention requires "
            "torch_npu.npu_sparse_flash_attention and npu_sparse_flash_attention_grad; "
            "select another backend in the ops config."
        )
    if query_offset is not None:
        if cu_seqlens is not None:
            raise ValueError("query_offset is not supported for TND inputs.")
        if query_offset + query.shape[1] != key.shape[1]:
            raise ValueError(
                "sparse_flash_attention expects the query block to be the suffix of the key prefix "
                f"(query_offset={query_offset}, query_length={query.shape[1]}, "
                f"key_length={key.shape[1]})."
            )
    if query.shape[-1] != SFA_QK_HEAD_DIM:
        raise NotImplementedError(
            f"The operator only accepts qk_head_dim={SFA_QK_HEAD_DIM} (the absorbed "
            f"MLA layout), got {query.shape[-1]}. W_UK must be folded into the query."
        )
    if key.shape[-2] != 1 or value.shape[-2] != 1:
        raise NotImplementedError(
            f"The operator only accepts kv_head_num=1, got key {key.shape[-2]} / "
            f"value {value.shape[-2]}. Pass the shared latent, not expanded K/V."
        )

    shared_kv = key is value
    query, key = query.contiguous(), key.contiguous()
    value = key if shared_kv else value.contiguous()
    query_rope, key_rope = _make_rope_pair(
        query,
        key,
        rope_head_dim,
        query_rope,
        key_rope,
    )

    layout = "BSND"
    actual_seq_qlen = None
    actual_seq_kvlen = None
    if cu_seqlens is not None:
        layout = "TND"
        actual_seq_qlen = cu_seqlens[1:].contiguous()
        actual_seq_kvlen = actual_seq_qlen
    else:
        # The kernel needs lengths even for a dense batch.
        query_length, key_length = query.shape[1], key.shape[1]
        if key_length < query_length:
            raise ValueError(
                "The index-selected attention expects the query block to be a suffix of the key "
                f"sequence; got query_length={query_length}, key_length={key_length}."
            )
        # sparse_mode=3 (rightDownCausal) already aligns the query block to the
        # end of the key sequence, so a KV-AllGather prefix attends causally
        # without an explicit query offset.
        actual_seq_qlen = torch.full((query.shape[0],), query_length, dtype=torch.int32, device=query.device)
        actual_seq_kvlen = torch.full((query.shape[0],), key_length, dtype=torch.int32, device=key.device)

    return _SparseFlashAttentionFunction.apply(
        query,
        key,
        value,
        topk_indices.unsqueeze(-2).to(torch.int32).contiguous(),
        query_rope,
        key_rope,
        scale,
        actual_seq_qlen,
        actual_seq_kvlen,
        sparse_mode,
        layout,
        return_softmax_stats,
        fuse_sinks,
        sinks,
    )


# GLM uses this export to check availability of the torch_npu path.
sparse_flash_attention_npu = sparse_flash_attention_ascendc if _HAS_TORCH_NPU_SFA else None


__all__ = ["sparse_flash_attention_ascendc", "sparse_flash_attention_npu"]
