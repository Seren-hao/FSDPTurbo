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
"""Subclass the supplied GLM54 model with Turbo fused operators and Expert Parallelism."""

from dataclasses import dataclass
from functools import lru_cache, partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.distributed.tensor import DTensor
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.glm_loop import modeling_glm_loop as hf
from transformers.models.glm_loop.configuration_glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)
from transformers.utils import can_return_tuple

from fsdp_turbo.distributed.expert_parallel.dispatcher import (
    all_to_all_single_autograd,
    alltoall_combine,
    alltoall_dispatch,
    dispatch_preprocess,
)
from .context_parallel import (
    all_reduce_cp_scalar_detached,
    gather_tnd_prefix_kv,
    infer_mm_token_type_ids,
    merge_local_vision_embeds,
)
from fsdp_turbo.ops.absorbed_sparse_flash_attention import absorbed_sparse_flash_attention
from fsdp_turbo.ops.add_rms_norm import add_rms_norm
from fsdp_turbo.ops.bf16_fp32_linear import bf16_fp32_linear
from fsdp_turbo.ops.causal_lightning_indexer import causal_lightning_indexer
from fsdp_turbo.ops.dual_bank_sparse_flash_mla import dual_bank_sparse_flash_mla
from fsdp_turbo.ops.dual_swiglu import dual_swiglu
from fsdp_turbo.ops.einsum import einsum
from fsdp_turbo.ops.flash_attention import flash_attention
from fsdp_turbo.ops.grouped_matmul import grouped_matmul
from fsdp_turbo.ops.indexer_kl_loss import indexer_kl_loss
from fsdp_turbo.ops.leading_partial_rope import leading_partial_rope
from fsdp_turbo.ops.moe import clamp_swiglu, permute, swiglu, unpermute
from fsdp_turbo.ops.partial_rope_hadamard import partial_rope_hadamard
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.rope import partial_rope, rope
from fsdp_turbo.ops.split_partial_rope import split_partial_rope
from fsdp_turbo.utils.model import attach_indexer_loss


def _selected_support_mask(indices: torch.Tensor, key_length: int) -> torch.Tensor:
    # Return a B1QK mask (True means excluded), ignoring invalid/duplicate slots.
    safe = indices.to(dtype=torch.int64, copy=True)
    safe.masked_fill_((safe < 0) | (safe >= key_length), key_length)
    mask = torch.ones(*indices.shape[:2], key_length + 1, dtype=torch.bool, device=indices.device)
    mask.scatter_(-1, safe, False)
    return mask[..., :key_length].unsqueeze(1).contiguous()


def _vision_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sequence_ends: tuple[int, ...],
) -> torch.Tensor:
    # Run packed TND vision bidirectional attention via consolidated ops.flash_attention.
    if query.device.type == "cpu" or any(t.dtype != torch.bfloat16 or t.shape[-1] > 512 for t in (query, key, value)):
        parts = []
        start = 0
        for end in sequence_ends:
            q_seg = query[start:end].transpose(0, 1).unsqueeze(0)
            k_seg = key[start:end].transpose(0, 1).unsqueeze(0)
            v_seg = value[start:end].transpose(0, 1).unsqueeze(0)
            out_seg = F.scaled_dot_product_attention(q_seg, k_seg, v_seg)
            parts.append(out_seg.squeeze(0).transpose(0, 1))
            start = end
        return torch.cat(parts, dim=0)
    return flash_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[-2],
        "TND",
        scale=query.shape[-1] ** -0.5,
        actual_seq_qlen=sequence_ends,
        actual_seq_kvlen=sequence_ends,
    )[0]


def _contig(tensor: torch.Tensor) -> torch.Tensor:
    """Avoid redundant copy dispatch when tensor is already contiguous."""
    return tensor if tensor.is_contiguous() else tensor.contiguous()


@lru_cache(maxsize=8)
def _hadamard_matrix(width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build an orthonormal Sylvester Hadamard matrix on ``device``."""
    matrix = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while matrix.shape[0] < width:
        matrix = torch.cat((torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)), dim=0)
    return (matrix * (width**-0.5)).to(dtype)


def _fused_hadamard(hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal Hadamard via a single FP32 projection."""
    width = hidden_states.shape[-1]
    if width & (width - 1):
        return hf.normalized_hadamard(hidden_states)
    matrix = _hadamard_matrix(width, hidden_states.device, torch.float32)
    return F.linear(hidden_states.float(), matrix).to(hidden_states.dtype)


def _apply_partial_rope_bsnd(tensor: torch.Tensor, cosine_half: torch.Tensor, sine_half: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE to the trailing rotary slice of a [B, S, H, D] tensor."""
    batch = tensor.shape[0]
    if batch == 1 and tensor.is_contiguous():
        return partial_rope(tensor, cosine_half[0], sine_half[0])
    chunks = [partial_rope(tensor[b : b + 1].contiguous(), cosine_half[b], sine_half[b]) for b in range(batch)]
    return torch.cat(chunks, dim=0)


class _LoopPV(torch.autograd.Function):
    """Mirror single-pass BF16 dual-bank CCE rounding with the original FP32 attention VJP."""

    @staticmethod
    def forward(ctx, probs, values, scores, indices):
        ctx.save_for_backward(probs, values)
        # Select the first prefix tile in Top-K order, not in dense key order.
        ids = indices[..., :128].long()
        valid = (ids >= 0) & (ids < scores.size(-1) // 2)
        safe = ids.masked_fill(~valid, 0)
        tile = scores.gather(-1, safe.unsqueeze(2).expand(-1, -1, scores.size(2), -1))
        ref = tile.masked_fill(~valid.unsqueeze(2), -torch.inf).amax(-1, keepdim=True)
        peak = scores.amax(-1, keepdim=True)
        # Empty initial tiles and extreme logits use the stable global reference.
        ref = torch.where(peak - ref <= 60.0, ref, peak)
        weights = (scores - ref).exp().flatten(1, 2)
        denom = weights.sum(-1, keepdim=True)
        acc = torch.bmm(weights.bfloat16().float(), values)
        # Fully masked rows have zero probabilities despite the finite score sentinel.
        return (acc / denom).masked_fill(probs.amax(-1, keepdim=True) == 0, 0.0)

    @staticmethod
    def backward(ctx, grad):
        # Straight-through treatment of the forward rounding. Preserve dP and dV
        # for the original unrounded softmax, including the shared K/V gradient.
        probs, values = ctx.saved_tensors
        with torch.autocast(device_type=grad.device.type, enabled=False):
            return torch.bmm(grad, values.transpose(1, 2)), torch.bmm(probs.transpose(1, 2), grad), None, None


def _latent_attention_block(query, key, latent, excluded, scale, need_stats, loop_indices=None):
    batch, length, heads, width = query.shape
    with torch.autocast(device_type=query.device.type, enabled=False):
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        scores = torch.bmm(query.reshape(batch, -1, width).to(dtype), key.to(dtype).transpose(1, 2))
        scores = scores.view(batch, length, heads, -1) * scale
        blocked = excluded.transpose(1, 2)
        scores = scores.masked_fill(blocked, -torch.inf)
        scores = scores.masked_fill(blocked.all(-1, keepdim=True), 0.0)
        maximum = total = None
        if need_stats:
            maximum = scores.amax(-1, keepdim=True)
            numerators = (scores - maximum).exp()
            total = numerators.sum(-1, keepdim=True)
            probs = numerators / total
            maximum = maximum.transpose(2, 3).contiguous()
            total = total.transpose(2, 3).contiguous()
        else:
            probs = scores.softmax(-1)
        probs = probs.masked_fill(blocked, 0.0)
        if loop_indices is not None and query.dtype == torch.bfloat16:
            context = _LoopPV.apply(probs.flatten(1, 2), latent.float(), scores.detach(), loop_indices)
        else:
            context = torch.bmm(probs.flatten(1, 2), latent.to(dtype))
    return context.view(batch, length, heads, -1).to(query.dtype), maximum, total


def _absorbed_selected_attention(query, query_rope, latent, key_rope, excluded, scale, need_stats, loop_indices=None):
    """Attend in latent space with FP32 scores and a single softmax across both banks."""
    query = torch.cat((query, query_rope), -1)
    key = torch.cat((latent, key_rope), -1)
    batch, length, heads, _ = query.shape
    # Bound one FP32 score tile to 64 MiB. Recompute large tiles during backward.
    rows = max(1, (1 << 24) // (batch * heads * key.size(1)))
    if length <= rows:
        return _latent_attention_block(query, key, latent, excluded, scale, need_stats, loop_indices)
    outputs = []
    for start in range(0, length, rows):
        block = slice(start, start + rows)
        args = (query[:, block], key, latent, excluded[:, :, block], scale, need_stats,
                None if loop_indices is None else loop_indices[:, block])
        if torch.is_grad_enabled():
            outputs.append(checkpoint(_latent_attention_block, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            outputs.append(_latent_attention_block(*args))
    return tuple(torch.cat(parts, 1) if parts[0] is not None else None for parts in zip(*outputs))


def _eager_selected_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    excluded: torch.Tensor,
    scale: float,
    need_stats: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact HF eager_attention_forward math in BSND layout with optional FP32 softmax stats."""
    scores = torch.matmul(query.transpose(1, 2), key.transpose(1, 2).transpose(2, 3)) * scale
    scores = scores.masked_fill(excluded, torch.finfo(query.dtype).min)
    maximum = total = None
    if need_stats:
        scores_fp32 = scores.float()
        max_bhs = scores_fp32.amax(dim=-1)
        exp_scores = (scores_fp32 - max_bhs.unsqueeze(-1)).exp()
        total_bhs = exp_scores.sum(dim=-1)
        probs = (exp_scores / total_bhs.unsqueeze(-1)).to(query.dtype)
        maximum = max_bhs.permute(0, 2, 1).unsqueeze(1).contiguous()
        total = total_bhs.permute(0, 2, 1).unsqueeze(1).contiguous()
    else:
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    output = torch.matmul(probs, value.transpose(1, 2)).transpose(1, 2).contiguous()
    return output, maximum, total


class Glm54FusedRMSNorm(hf.GlmLoopRMSNorm):
    """Dispatch RMSNorm through the semantic fused kernel on accelerator devices."""

    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        *,
        return_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Normalize a tensor or fuse a pending (update, residual) pair before BF16 rounding."""
        weight = self.weight
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        if isinstance(hidden_states, tuple):
            update, residual = hidden_states
            flat = residual.reshape(-1, residual.size(-1)).contiguous()
            normalized, summed = add_rms_norm(flat, update.reshape_as(flat).contiguous(), weight, self.variance_epsilon)
            normalized = normalized.view_as(residual)
            return (normalized, summed.view_as(residual)) if return_residual else normalized
        if hidden_states.device.type == "cpu":
            normalized = super().forward(hidden_states)
        else:
            normalized = rms_norm(hidden_states, weight, self.variance_epsilon)
        return (normalized, hidden_states) if return_residual else normalized


def swap_fused_rms_norm(root: nn.Module) -> int:
    """Replace eager GlmLoopRMSNorm modules in-place, sharing their weights."""
    replaced = 0
    for parent in list(root.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, hf.GlmLoopRMSNorm) and not isinstance(child, Glm54FusedRMSNorm):
                fused = Glm54FusedRMSNorm(child.weight.shape[-1], eps=child.variance_epsilon)
                fused.weight = child.weight
                setattr(parent, child_name, fused)
                replaced += 1
    return replaced


class Glm54VisionAttention(hf.GlmLoopVisionAttention):
    """Vision attention with fused non-interleaved RoPE and VisionFlashAttention on NPU."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if hidden_states.device.type == "cpu":
            return super().forward(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        cos, sin = position_embeddings
        cos_half = cos[:, : cos.shape[-1] // 2].unsqueeze(0).unsqueeze(2)
        sin_half = sin[:, : sin.shape[-1] // 2].unsqueeze(0).unsqueeze(2)
        query_states = rope(query_states.unsqueeze(0), cos_half, sin_half, interleaved=False).squeeze(0)
        key_states = rope(key_states.unsqueeze(0), cos_half, sin_half, interleaved=False).squeeze(0)
        attn_output = _vision_flash_attention(
            query_states,
            key_states,
            value_states,
            sequence_ends=tuple(cu_seqlens[1:].tolist()),
        )
        return self.proj(attn_output.reshape(seq_length, -1).contiguous())


class Glm54VisionMLP(hf.GlmLoopVisionMLP):
    """Vision MLP with fused SwiGLU on NPU."""

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if hidden_state.device.type == "cpu":
            return super().forward(hidden_state)
        merged = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            return self.down_proj(clamp_swiglu(merged, dim=-1, fused=True, limit=float(self.swiglu_limit)))
        return self.down_proj(swiglu(merged, dim=-1, fused=True))


class Glm54VisionPatchMerger(hf.GlmLoopVisionPatchMerger):
    """Vision patch merger with fused SwiGLU on NPU."""

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if hidden_state.device.type == "cpu":
            return super().forward(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(self.proj(hidden_state)))
        merged = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            return self.down_proj(clamp_swiglu(merged, dim=-1, fused=True, limit=float(self.swiglu_limit)))
        return self.down_proj(swiglu(merged, dim=-1, fused=True))


class Glm54VisionModel(hf.GlmLoopVisionModel):
    """Vision tower assembling fused attention, MLP and merger subclasses."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__(config)
        for idx in range(len(self.blocks)):
            self.blocks[idx].attn = Glm54VisionAttention(config)
            self.blocks[idx].mlp = Glm54VisionMLP(config, bias=config.attention_bias)
        self.merger = Glm54VisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
            swiglu_limit=config.swiglu_limit,
            norm_eps=config.rms_norm_eps,
        )
        self.post_init()


class Glm54MLP(hf.GlmLoopMLP):
    """Dense/shared MLP with backend-dispatched dual-input SwiGLU."""

    def input_projections(self, x: torch.Tensor):
        return (self.gate_proj(x), self.up_proj(x))

    def output_projection(self, proj) -> torch.Tensor:
        gate, up = proj
        return self.down_proj(dual_swiglu(gate, up))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(dual_swiglu(self.gate_proj(x), self.up_proj(x)))


class Glm54Experts(hf.GlmLoopExperts):
    """Keep HF tensors and native grouped_mm FP32 routing reduction with modular fused/EP paths.

    The parent hf.GlmLoopExperts is wrapped by transformers' experts dispatch, which would
    bypass this forward for known implementations; the marker below keeps transformers'
    ``_can_set_experts_implementation`` source heuristic satisfied so the config default
    stays "grouped_mm" and this Turbo grouped_matmul path is actually taken.
    """

    # @use_experts_implementation (marker only; see docstring - the dispatch itself is intentionally not used)
    def _apply_expert_activation(self, gate_up: torch.Tensor, use_fused_swiglu: bool) -> torch.Tensor:
        if use_fused_swiglu:
            return swiglu(gate_up, dim=-1, fused=True)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def _apply_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Activation hook consumed by MoonEP dispatcher."""
        return self._apply_expert_activation(gate_up, use_fused_swiglu=gate_up.device.type != "cpu")

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Replace native grouped matmuls, SwiGLU and permutation through semantic ops."""
        if self.config._experts_implementation != "grouped_mm":
            return super().forward(hidden_states, top_k_index, top_k_weights)
        assignments = top_k_index.reshape(-1)
        on_cpu = hidden_states.device.type == "cpu"
        if not on_cpu and not torch.are_deterministic_algorithms_enabled():
            counts = torch.histc(assignments.float(), bins=self.num_experts, min=0, max=self.num_experts - 1).to(
                torch.int64
            )
        else:
            counts = torch.bincount(assignments, minlength=self.num_experts).to(torch.int64)
        use_fused_swiglu = not on_cpu
        use_fused_permute = not on_cpu

        gate_up_weight, down_weight = self.gate_up_proj, self.down_proj
        if not on_cpu and isinstance(gate_up_weight, DTensor):
            gate_up_weight, down_weight = gate_up_weight.to_local(), down_weight.to_local()

        if use_fused_permute:
            permuted_inputs, sorted_indices = permute(hidden_states, top_k_index, use_eager=False)
        else:
            order = assignments.argsort()
            permuted_inputs = hidden_states[order // top_k_index.shape[1]]

        gate_up = grouped_matmul(permuted_inputs, counts, gate_up_weight)
        intermediate = self._apply_expert_activation(gate_up, use_fused_swiglu=use_fused_swiglu)
        grouped_outputs = grouped_matmul(intermediate, counts, down_weight)

        if use_fused_permute:
            return unpermute(grouped_outputs, sorted_indices, probs=top_k_weights, use_eager=False)
        weighted = grouped_outputs * top_k_weights.reshape(-1)[order, None]
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        routed = weighted[inverse].view(hidden_states.shape[0], top_k_index.shape[1], hidden_states.shape[1])
        return routed.sum(dim=1).to(hidden_states.dtype)

    def ep_forward(self, hidden_states: torch.Tensor, split_list: torch.Tensor) -> torch.Tensor:
        """Local expert compute callback for generic EP dispatchers (e.g. domino/all2all)."""
        on_cpu = hidden_states.device.type == "cpu"
        use_fused_swiglu = not on_cpu
        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj
        if hidden_states.numel() == 0:
            intermediate = F.linear(hidden_states, gate_up_proj.sum(dim=0))
            return (
                F.linear(self._apply_expert_activation(intermediate, use_fused_swiglu=False), down_proj.sum(dim=0))
                * 0.0
            )
        m_split = split_list
        if not on_cpu and (m_split == 0).any():
            keep = m_split != 0
            m_split = m_split[keep]
            gate_up_proj = gate_up_proj[keep]
            down_proj = down_proj[keep]
        gate_up = grouped_matmul(hidden_states, m_split, gate_up_proj)
        gated = self._apply_expert_activation(gate_up, use_fused_swiglu=use_fused_swiglu)
        return grouped_matmul(gated, m_split, down_proj)

    def ep_forward_eager(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup,
        fixed_router: bool,
    ) -> torch.Tensor:
        """Custom EP path with eager permutation and exact FP32 routing reduction."""
        return self._ep_forward(
            hidden_states,
            top_k_index,
            top_k_weights,
            ep_group=ep_group,
            fixed_router=fixed_router,
            fused=False,
        )

    def ep_forward_fused(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup,
        fixed_router: bool,
    ) -> torch.Tensor:
        """Custom EP path with fused permutation, SwiGLU and grouped matmul."""
        return self._ep_forward(
            hidden_states,
            top_k_index,
            top_k_weights,
            ep_group=ep_group,
            fixed_router=fixed_router,
            fused=True,
        )

    def _ep_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup,
        fixed_router: bool,
        fused: bool,
    ) -> torch.Tensor:
        from fsdp_turbo.distributed.expert_parallel.utils import (
            fixed_router_for_debug,
            normalize_expert_args,
        )

        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        if fixed_router:
            top_k_index, top_k_weights = fixed_router_for_debug(top_k_index, top_k_weights, self.num_global_experts)

        orig_shape = hidden_states.shape
        on_cpu = hidden_states.device.type == "cpu"
        fused = fused and not on_cpu
        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj
        hidden_states = hidden_states.reshape(-1, gate_up_proj.shape[-1])

        expert_ids_per_ep_rank = getattr(
            self,
            "expert_ids_per_ep_rank",
            torch.zeros(self.num_global_experts, dtype=torch.int32, device=top_k_index.device),
        )
        indices, split_sizes = dispatch_preprocess(
            ep_group, top_k_index, self.num_global_experts, expert_ids_per_ep_rank
        )
        if fused and (indices[0] == 0).all():
            fused = False

        hidden_states, unpermute_indices = alltoall_dispatch(
            ep_group, hidden_states, top_k_index, indices, split_sizes, fused
        )
        if hidden_states.numel():
            m_split = indices[0]
            local_gate_up, local_down = gate_up_proj, down_proj
            if fused and (m_split == 0).any():
                keep = m_split != 0
                m_split = m_split[keep]
                local_gate_up = local_gate_up[keep]
                local_down = local_down[keep]
            gate_up = grouped_matmul(hidden_states, m_split, local_gate_up)
            gated = self._apply_expert_activation(gate_up, use_fused_swiglu=fused)
            hidden_states = grouped_matmul(gated, m_split, local_down)
        else:
            # Keep zero-token local experts connected to autograd for FSDP/EFSDP.
            intermediate = F.linear(hidden_states, gate_up_proj.sum(dim=0))
            hidden_states = (
                F.linear(self._apply_expert_activation(intermediate, use_fused_swiglu=False), down_proj.sum(dim=0))
                * 0.0
            )

        if fused:
            out = alltoall_combine(ep_group, hidden_states, top_k_weights, unpermute_indices, split_sizes, True)
        else:
            # Preserve exact HF FP32 routing multiplication & summation (avoid in-place bf16 truncation).
            unpermute_indices1, unpermute_indices2 = unpermute_indices
            input_split, output_splits = split_sizes
            hidden_states = unpermute(hidden_states, unpermute_indices2, use_eager=True)
            hidden_states = all_to_all_single_autograd(
                hidden_states, input_split.tolist(), output_splits.tolist(), ep_group
            )
            restored = unpermute(hidden_states, unpermute_indices1, probs=None, use_eager=True)
            routed = restored.view(-1, top_k_weights.shape[1], restored.shape[-1]) * top_k_weights.unsqueeze(-1)
            out = routed.sum(dim=1).to(restored.dtype)

        return out.view(orig_shape)


from contextvars import ContextVar
_glm54_slot = ContextVar("glm54_execution_slot", default=None)


class Glm54MoE(hf.GlmLoopMoE):
    """Assemble the grouped expert and optional fused shared expert subclasses."""

    def __init__(self, config: GlmLoopTextConfig) -> None:
        super().__init__(config)
        self.replay_extra_slots = (config.loop_cycles - 1) * config.loop_layers
        self.experts = Glm54Experts(config)
        self.shared_experts = Glm54MLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def _run_gate(self, hidden_states: torch.Tensor):
        if (
            self.gate.router_dtype == "float32"
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.gate.weight, DTensor)
        ):
            flat_h = hidden_states.reshape(-1, self.gate.hidden_dim)
            w = self.gate.weight
            w_f32 = w if w.dtype == torch.float32 else w.float()
            router_logits = bf16_fp32_linear(flat_h, w_f32)
            scores = router_logits.sigmoid()
            topk_indices = (
                (scores + self.gate.e_score_correction_bias).topk(self.gate.top_k, dim=-1, sorted=False).indices
            )
        else:
            router_logits, scaled_weights, topk_indices = self.gate(hidden_states)
            scores = None

        from fsdp_turbo.rl_accelerate.router_replay.router_replay import resolve_router_replay

        selected = resolve_router_replay(topk_indices, execution_slot=_glm54_slot.get())
        if hidden_states.dtype != torch.bfloat16 and selected is topk_indices:
            return router_logits, scaled_weights, selected
        if scores is None:
            scores = router_logits.float().sigmoid()
        weights = self._expert_weights(scores, selected, hidden_states.dtype)
        return router_logits, weights, selected

    def _expert_weights(self, scores: torch.Tensor, selected: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        weights = scores.gather(1, selected.long())
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        if dtype == torch.bfloat16:
            # SGLang rounds normalized probabilities before combining the experts.
            weights = weights.bfloat16().float()
        else:
            weights = weights * self.gate.routed_scaling_factor
        return weights

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self._run_gate(hidden_states)
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        if isinstance(getattr(self.experts.forward, "__func__", None), partial):
            shared_proj = None
            shared_output = None

            def _project_shared() -> None:
                nonlocal shared_proj
                shared_proj = self.shared_experts.input_projections(residuals)

            def _finish_shared() -> None:
                nonlocal shared_proj, shared_output
                if shared_proj is None:
                    shared_output = self.shared_experts(residuals)
                else:
                    shared_output = self.shared_experts.output_projection(shared_proj)
                    shared_proj = None

            routed = self.experts(
                flat,
                topk_indices,
                topk_weights,
                dispatch_overlap=_project_shared,
                combine_overlap=_finish_shared,
            ).view(*orig_shape)
            if shared_output is None:
                _finish_shared()
        else:
            routed = self.experts(flat, topk_indices, topk_weights).view(*orig_shape)
            shared_output = self.shared_experts(residuals)
        if hidden_states.dtype == torch.bfloat16:
            routed = routed * self.gate.routed_scaling_factor
        return routed + shared_output


class Glm54Indexer(hf.GlmLoopIndexer):
    """Retain differentiable Indexer inputs while detaching token selection."""

    def _project_weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.dtype == torch.bfloat16
            and not isinstance(self.weights_proj.weight, DTensor)
            and self.weights_proj.weight.dtype == torch.float32
            and self.weights_proj.bias is None
        ):
            weights = bf16_fp32_linear(
                hidden_states.reshape(-1, hidden_states.shape[-1]), self.weights_proj.weight
            ).view(*hidden_states.shape[:-1], -1)
        else:
            weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype))
        # Match the BF16 projection output before FP32 head and attention scaling.
        return weights.bfloat16().float() if hidden_states.dtype == torch.bfloat16 else weights

    def build_index_tensors(
        self,
        hidden_states: torch.Tensor,
        query_residual: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build BSND Indexer queries/keys and per-head weights scaled by ``n_heads**-0.5 * softmax_scale``."""
        batch, sequence, _ = hidden_states.shape
        cos, sin = position_embeddings
        query = self.wq_b(query_residual).view(batch, sequence, self.n_heads, self.head_dim)
        key = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        on_cpu = hidden_states.device.type == "cpu"
        hadamard_fn = hf.normalized_hadamard if on_cpu else _fused_hadamard
        use_fused_idx_rope = (
            not on_cpu
            and batch == 1
            and self.head_dim == 128
            and self.qk_rope_head_dim == 64
            and query.dtype == torch.bfloat16
        )
        if use_fused_idx_rope:
            cos_half = cos[0, :, :32]
            sin_half = sin[0, :, :32]
            if self.n_heads == 32:
                query_index = partial_rope_hadamard(query, cos_half, sin_half)
                key_index = hadamard_fn(leading_partial_rope(key, cos_half, sin_half).squeeze(2)).unsqueeze(2)
            else:
                query_index = hadamard_fn(leading_partial_rope(query, cos_half, sin_half))
                key_index = hadamard_fn(leading_partial_rope(key, cos_half, sin_half).squeeze(2)).unsqueeze(2)
        else:
            query_rope, query_nope = query.split([self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], -1)
            key_rope, key_nope = key.split([self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], -1)
            if not on_cpu:
                # HF apply_rotary_pos_emb_interleave outputs half-split [even_rot, odd_rot];
                # preserve this exact channel layout before the permutation-sensitive Hadamard transform.
                cos_half = cos[..., : cos.shape[-1] // 2].unsqueeze(2)
                sin_half = sin[..., : sin.shape[-1] // 2].unsqueeze(2)
                query_rope = torch.cat((query_rope[..., ::2], query_rope[..., 1::2]), dim=-1)
                key_rope = torch.cat((key_rope[..., ::2], key_rope[..., 1::2]), dim=-1)
                query_rope = rope(query_rope, cos_half, sin_half, interleaved=False)
                key_rope = rope(key_rope, cos_half, sin_half, interleaved=False)
            else:
                query_rope, key_rope = hf.apply_rotary_pos_emb_interleave(
                    query_rope, key_rope, cos, sin, unsqueeze_dim=2
                )
            query_index = hadamard_fn(torch.cat((query_rope, query_nope), -1))
            key_index = hadamard_fn(torch.cat((key_rope, key_nope), -1).squeeze(2)).unsqueeze(2)
        weights = self._project_weights(hidden_states)
        weights = weights * self.n_heads**-0.5 * self.softmax_scale
        return query_index, key_index, weights


class _TP4Output(torch.autograd.Function):
    """Keep split rounding in forward and use dense GEMMs for the linear VJP."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        # Use strided views so the four projections share one batched GEMM.
        width = x.shape[-1] // 4
        xs = x.reshape(-1, 4, width).transpose(0, 1)
        ws = weight.reshape(weight.shape[0], 4, width).permute(1, 2, 0)
        a, b, c, d = torch.bmm(xs, ws).unbind(0)
        return ((a + c) + (b + d)).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        # Every summand gets the same upstream gradient. Concatenate all four column blocks implicitly.
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            dw = grad.reshape(-1, grad.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        return dx, dw


class Glm54Attention(hf.GlmLoopAttention):
    """Absorbed selected-support attention over the current cycle, prefixed by the cycle-0 KV bank when looping.

    The indexer forward stays under ``no_grad`` for token selection; a differentiable KL term against the
    attention statistics trains the indexer parameters only when ``indexer_loss_coeff`` is positive.
    """

    def __init__(self, config: GlmLoopTextConfig, layer_idx: int, indexer_backward_scale: float = 1.0) -> None:
        super().__init__(config, layer_idx)
        if not hasattr(self, "config"):
            self.config = config
        if self.indexer is not None:
            # HF offsets coda indexers to their effective (loop-expanded) layer slot; keep that ``layer_idx``.
            self.indexer = Glm54Indexer(config, self.indexer.layer_idx)
        self.indexer_backward_scale = indexer_backward_scale
        self.indexer_loss = None
        self.cp_runtime = None
        self.window_size = int(getattr(config, "loop_swa_window", 128))
        self.align_mla = getattr(config, "align_mla", True)
        # Diagnostic only: CCE rounding improves rollout parity at a cost to FP64 accuracy and throughput.
        self.align_loop_pv = getattr(config, "align_loop_pv", False)
        self.align_qkv_a = getattr(config, "align_qkv_a", True)
        tp = getattr(config, "rollout_tp_size", 4)
        dp = getattr(config, "rollout_attn_dp_size", 1)
        cp = getattr(config, "rollout_attn_cp_size", 1)
        self.align_o_proj = getattr(config, "enable_rollout_o_proj_alignment", True) and tp == 4 * dp * cp
        self.compress_ratio = 1

    def _project_qkv_a(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Match the merged rollout GEMM without changing parameter or checkpoint names."""
        q, kv = self.q_a_proj, self.kv_a_proj_with_mqa
        if (
            not self.align_qkv_a
            or x.dtype != torch.bfloat16
            or type(q) is not nn.Linear
            or type(kv) is not nn.Linear
            or q.weight.dtype != x.dtype
            or kv.weight.dtype != x.dtype
            or isinstance(q.weight, DTensor)
            or isinstance(kv.weight, DTensor)
            or q.bias is not None
            or kv.bias is not None
        ):
            return q(x), kv(x)
        merged = F.linear(x, torch.cat((q.weight, kv.weight), dim=0))
        return merged.split((q.out_features, kv.out_features), dim=-1)

    def _project_output(self, x: torch.Tensor) -> torch.Tensor:
        """Emulate the four attention ranks and their pairwise BF16 reduction."""
        proj = self.o_proj
        if (
            not self.align_o_proj
            or x.dtype != torch.bfloat16
            or type(proj) is not nn.Linear
            or proj.weight.dtype != x.dtype
            or isinstance(proj.weight, DTensor)
            or proj.bias is not None
            or proj.in_features % 4
        ):
            return proj(x)
        return _TP4Output.apply(x, proj.weight)

    def _project_kv(self, latent: torch.Tensor, key_rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand BSND latents ``[B, (1,) S, R]`` into per-head key ``[B,S,H,nope+rope]`` and value ``[B,S,H,v]``."""
        batch, _, sequence, _ = key_rope.shape
        projected = self.kv_b_proj(latent).view(
            batch, sequence, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        key_nope, values = projected.split([self.qk_nope_head_dim, self.v_head_dim], -1)
        key = torch.cat((key_nope, key_rope.transpose(1, 2).expand(-1, -1, self.num_heads, -1)), -1).contiguous()
        return key, values

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: object | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        loop_cache_idx: int | None = None,
        loop_prefix_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_window_mask: torch.Tensor | None = None,
        _pure_causal_mask: bool = False,
        _bsnd_query_mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, None, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Execute equal-length training without a generation KV cache; later cycles attend to cycle-0 KV."""
        if cache is not None:
            raise ValueError("Glm54Attention native training does not support a generation KV cache.")
        if self.cp_runtime is not None and self.cp_runtime.plan is not None:
            return self._forward_tnd(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                loop_prefix_key_values=loop_prefix_key_values,
            )
        batch, sequence = hidden_states.shape[:-1]
        cos, sin = position_embeddings
        query_a, kv_a = self._project_qkv_a(hidden_states)
        query_residual = self.q_a_layernorm(query_a)
        query_bsnd = self.q_b_proj(query_residual).view(batch, sequence, -1, self.qk_head_dim)
        latent, key_rope_raw = kv_a.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], -1
        )
        latent = self.kv_a_layernorm(latent)
        key_rope_bsnd = key_rope_raw.view(batch, sequence, 1, self.qk_rope_head_dim)

        on_cpu = hidden_states.device.type == "cpu"
        use_fast_sfa_smla = (
            not on_cpu
            and _pure_causal_mask
            and (loop_prefix_key_values is None or prev_topk_indices is not None)
            and batch == 1
            and query_bsnd.shape[2] == 64
            and self.qk_nope_head_dim == 192
            and self.qk_rope_head_dim == 64
            and query_bsnd.dtype == torch.bfloat16
        )
        if not on_cpu:
            cos_half = cos[..., : cos.shape[-1] // 2]
            sin_half = sin[..., : sin.shape[-1] // 2]
            if use_fast_sfa_smla:
                query_nope, query_rope_bsnd = split_partial_rope(query_bsnd, cos_half[0], sin_half[0])
            else:
                query_bsnd = _apply_partial_rope_bsnd(query_bsnd, cos_half, sin_half)
                query_nope = query_bsnd[..., : self.qk_nope_head_dim]
                query_rope_bsnd = query_bsnd[..., self.qk_nope_head_dim :]
            key_rope_bsnd = rope(key_rope_bsnd, cos_half.unsqueeze(2), sin_half.unsqueeze(2), interleaved=True)
            key_rope = key_rope_bsnd.transpose(1, 2)
        else:
            query_states = query_bsnd.transpose(1, 2)
            query_nope_t, query_rope_t = query_states.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
            query_rope_t, key_rope = hf.apply_rotary_pos_emb_interleave(
                query_rope_t, key_rope_bsnd.transpose(1, 2), cos, sin, unsqueeze_dim=1
            )
            query_bsnd = torch.cat((query_nope_t, query_rope_t), -1).transpose(1, 2).contiguous()
            query_nope = query_bsnd[..., : self.qk_nope_head_dim]
            query_rope_bsnd = query_bsnd[..., self.qk_nope_head_dim :]
            key_rope_bsnd = key_rope.transpose(1, 2)

        # HF layout [B,1,S,R] / [B,1,S,rope]: returned for the next cycle's loop_prefix_key_values.
        key_values = (latent.unsqueeze(1), key_rope)
        if loop_prefix_key_values is None:
            # First execution of this layer in this pass (prelude/coda or loop cycle 0): clear the stale metric.
            self.indexer_loss = None
        coefficient = getattr(self.config, "indexer_loss_coeff", 0.0)
        train_indexer = self.training and torch.is_grad_enabled() and coefficient > 0
        runs_indexer = loop_prefix_key_values is None and self.indexer is not None
        query_index = key_index = weights = None
        if runs_indexer:
            query_index, key_index, weights = self.indexer.build_index_tensors(
                hidden_states.detach(), query_residual.detach(), position_embeddings
            )
            with torch.no_grad():
                topk_count = min(self.indexer.index_topk, sequence)
                indices, _ = causal_lightning_indexer(query_index, key_index, weights, topk_count, use_flashinfer=True)
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared or looped DSA attention requires Top-K indices from the first cycle.")
            indices = prev_topk_indices

        use_catlass_sfa = (
            not on_cpu
            and loop_prefix_key_values is None
            and _pure_causal_mask
            and batch == 1
            and sequence <= 16384
            and query_bsnd.dtype == torch.bfloat16
            and indices.shape[-1] <= 2048
        )
        use_catlass_smla = (
            not on_cpu
            and loop_prefix_key_values is not None
            and _pure_causal_mask
            and prev_topk_indices is not None
            and batch == 1
            and sequence == 16384
            and self.num_heads == 64
            and self.kv_lora_rank == 512
            and query_bsnd.dtype == torch.bfloat16
            and prev_topk_indices.shape[-1] <= 2048
        )
        absorbed_query_nope = None
        if self.align_mla or use_catlass_sfa or use_catlass_smla:
            projection_weight = self.kv_b_proj.weight
            if isinstance(projection_weight, DTensor):
                projection_weight = projection_weight.to_local()
            projection_weight_3d = projection_weight.view(
                self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
            )
            w_uk = projection_weight_3d[:, : self.qk_nope_head_dim]
            w_uv = projection_weight_3d[:, self.qk_nope_head_dim :]
            absorbed_query_nope = _contig(einsum("bsgd,grd->bsgr", query_nope, w_uk.transpose(-1, -2)))
            qr_contig = _contig(query_rope_bsnd)
            kr_contig = _contig(key_rope_bsnd)
            lat_4d = _contig(latent.unsqueeze(2))
        if use_catlass_sfa:
            sfa_out, maximum, total = absorbed_sparse_flash_attention(
                absorbed_query_nope,
                lat_4d,
                qr_contig,
                kr_contig,
                _contig(indices.unsqueeze(2)),
                self.scaling,
            )
            output = einsum("bsgd,grd->bsgr", sfa_out, w_uv)
        elif use_catlass_smla:
            prefix_latent, prefix_key_rope = loop_prefix_key_values
            smla_out = dual_bank_sparse_flash_mla(
                absorbed_query_nope,
                lat_4d,
                _contig(prefix_latent.transpose(1, 2)),
                _contig(prev_topk_indices.unsqueeze(2).to(torch.int32)),
                qr_contig,
                kr_contig,
                _contig(prefix_key_rope.transpose(1, 2)),
                self.scaling,
                cmp_ratio=1,
            )
            output = einsum("bsgd,grd->bsgr", smla_out, w_uv)
            maximum = total = None
        else:
            excluded = _selected_support_mask(indices, sequence)
            if attention_mask is not None:
                excluded = excluded | (attention_mask != 0)
            if loop_prefix_key_values is not None:
                if loop_window_mask is None:
                    raise ValueError("Looped cycles require the sliding-window mask over the current KV bank.")
                prefix_latent, prefix_rope = loop_prefix_key_values
                latent_bank = torch.cat((prefix_latent.squeeze(1), latent), 1)
                rope_bank = torch.cat((prefix_rope, key_rope), 2)
                excluded = torch.cat((excluded, loop_window_mask != 0), -1)
            else:
                latent_bank, rope_bank = latent, key_rope
            need_stats = train_indexer and runs_indexer
            if self.align_mla:
                context, maximum, total = _absorbed_selected_attention(
                    absorbed_query_nope, query_rope_bsnd, latent_bank, rope_bank.squeeze(1),
                    excluded, self.scaling, need_stats,
                    loop_indices=indices if self.align_loop_pv and loop_prefix_key_values is not None else None,
                )
                output = einsum("bsgd,grd->bsgr", context, w_uv)
            else:
                key, values = self._project_kv(latent_bank.unsqueeze(1), rope_bank)
                output, maximum, total = _eager_selected_attention(
                    torch.cat((query_nope, query_rope_bsnd), -1), key, values, excluded, self.scaling, need_stats
                )
        if train_indexer and runs_indexer:
            with torch.no_grad():
                if absorbed_query_nope is not None:
                    teacher_query = _contig(absorbed_query_nope.detach())
                else:
                    projection_weight = self.kv_b_proj.weight
                    if hasattr(projection_weight, "to_local"):
                        projection_weight = projection_weight.to_local()
                    projection_weight = projection_weight.view(
                        self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
                    )
                    w_uk_t = projection_weight[:, : self.qk_nope_head_dim]
                    teacher_query = (
                        torch.einsum("bshq,hqr->bshr", query_nope, w_uk_t).contiguous()
                        if on_cpu
                        else _contig(einsum("bsgd,grd->bsgr", query_nope, w_uk_t.transpose(-1, -2)))
                    )
                teacher_key = _contig(latent.unsqueeze(2))
            loss = (
                indexer_kl_loss(
                    teacher_query,
                    teacher_key,
                    query_index,
                    key_index,
                    weights,
                    indices,
                    maximum,
                    total,
                    self.scaling,
                    _contig(query_rope_bsnd),
                    _contig(key_rope_bsnd),
                    query_mask=_bsnd_query_mask,
                )
                * coefficient
            )
            self.indexer_loss = loss.detach()
            output = attach_indexer_loss(output, loss, self.indexer_backward_scale)
        attn_output = self._project_output(output.reshape(batch, sequence, -1).contiguous())
        return attn_output, None, indices, key_values

    def _forward_tnd(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        prev_topk_indices: torch.Tensor | None = None,
        loop_prefix_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, None, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Packed-TND KV-AllGather context-parallel forward (cycle-0 SFA + cycle-1 dual-bank SMLA)."""
        batch, sequence = hidden_states.shape[:-1]
        if batch != 1:
            raise ValueError(f"Glm54Attention TND forward requires batch size 1, got {batch}.")
        cos, sin = position_embeddings
        query_a, kv_a = self._project_qkv_a(hidden_states)
        query_residual = self.q_a_layernorm(query_a)
        query_bsnd = self.q_b_proj(query_residual).view(1, sequence, -1, self.qk_head_dim)
        latent, key_rope_raw = kv_a.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], -1
        )
        latent = self.kv_a_layernorm(latent)
        key_rope_bsnd = key_rope_raw.view(1, sequence, 1, self.qk_rope_head_dim)

        on_cpu = hidden_states.device.type == "cpu"
        use_fast_rope = (
            not on_cpu
            and query_bsnd.shape[2] == 64
            and self.qk_nope_head_dim == 192
            and self.qk_rope_head_dim == 64
            and query_bsnd.dtype == torch.bfloat16
        )
        if not on_cpu:
            cos_half = cos[..., : cos.shape[-1] // 2]
            sin_half = sin[..., : sin.shape[-1] // 2]
            if use_fast_rope:
                query_nope, query_rope_bsnd = split_partial_rope(query_bsnd, cos_half[0], sin_half[0])
            else:
                query_bsnd = _apply_partial_rope_bsnd(query_bsnd, cos_half, sin_half)
                query_nope = query_bsnd[..., : self.qk_nope_head_dim]
                query_rope_bsnd = query_bsnd[..., self.qk_nope_head_dim :]
            key_rope_bsnd = rope(key_rope_bsnd, cos_half.unsqueeze(2), sin_half.unsqueeze(2), interleaved=True)
            key_rope = key_rope_bsnd.transpose(1, 2)
        else:
            query_states = query_bsnd.transpose(1, 2)
            query_nope_t, query_rope_t = query_states.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
            query_rope_t, key_rope = hf.apply_rotary_pos_emb_interleave(
                query_rope_t, key_rope_bsnd.transpose(1, 2), cos, sin, unsqueeze_dim=1
            )
            query_bsnd = torch.cat((query_nope_t, query_rope_t), -1).transpose(1, 2).contiguous()
            query_nope = query_bsnd[..., : self.qk_nope_head_dim]
            query_rope_bsnd = query_bsnd[..., self.qk_nope_head_dim :]
            key_rope_bsnd = key_rope.transpose(1, 2)

        key_values = (latent.unsqueeze(1), key_rope)
        if loop_prefix_key_values is None:
            self.indexer_loss = None

        runtime = self.cp_runtime
        plan = runtime.plan
        cp_world_size = plan.world_size
        raw_valid_end = runtime.shared.get("tnd_valid_end")
        valid_end = int(plan.cu_ends[-1] if raw_valid_end is None else raw_valid_end)
        total_tokens = valid_end

        projection_weight = self.kv_b_proj.weight
        if isinstance(projection_weight, DTensor):
            projection_weight = projection_weight.to_local()
        projection_weight_3d = projection_weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_uk = projection_weight_3d[:, : self.qk_nope_head_dim]
        w_uv = projection_weight_3d[:, self.qk_nope_head_dim :]
        use_fused = not on_cpu
        absorbed_query_nope = (
            _contig(einsum("bsgd,grd->bsgr", query_nope, w_uk.transpose(-1, -2)))
            if use_fused
            else torch.einsum("bshq,hqr->bshr", query_nope, w_uk).contiguous()
        )
        q_tnd = absorbed_query_nope[0].contiguous()
        qr_tnd = query_rope_bsnd[0].contiguous()
        local_kv_packed = torch.cat((latent, key_rope_bsnd.squeeze(2)), dim=-1)

        coefficient = getattr(self.config, "indexer_loss_coeff", 0.0)
        train_indexer = self.training and torch.is_grad_enabled() and coefficient > 0
        runs_indexer = loop_prefix_key_values is None and self.indexer is not None

        if loop_prefix_key_values is None:
            kv_all, cu_q, cu_kv = gather_tnd_prefix_kv(runtime, local_kv_packed, halo_only=False)
            end_q, end_kv = cu_q[1:], cu_kv[1:]
            k_tnd = kv_all[:, : self.kv_lora_rank].unsqueeze(1).contiguous()
            kr_tnd = kv_all[:, self.kv_lora_rank :].unsqueeze(1).contiguous()

            qi_tnd = ki_tnd = w_tnd = None
            if runs_indexer:
                query_index, key_index_local, weights = self.indexer.build_index_tensors(
                    hidden_states.detach(), query_residual.detach(), position_embeddings
                )
                qi_tnd = query_index[0].contiguous()
                w_tnd = weights[0].contiguous()
                ki_packed, _, _ = gather_tnd_prefix_kv(runtime, key_index_local.squeeze(2), halo_only=False)
                ki_tnd = ki_packed.unsqueeze(1).contiguous()
                with torch.no_grad():
                    indices_tnd, _ = causal_lightning_indexer(
                        qi_tnd,
                        ki_tnd,
                        w_tnd,
                        self.indexer.index_topk,
                        actual_seq_lengths_query=end_q,
                        actual_seq_lengths_key=end_kv,
                    )
                indices = indices_tnd.unsqueeze(0)
            else:
                if prev_topk_indices is None:
                    raise ValueError("Shared or looped DSA attention requires Top-K indices from the first cycle.")
                indices = prev_topk_indices
                indices_tnd = indices[0]

            sfa_out, maximum, total = absorbed_sparse_flash_attention(
                q_tnd,
                k_tnd,
                qr_tnd,
                kr_tnd,
                indices_tnd.unsqueeze(1).contiguous(),
                self.scaling,
                actual_seq_lengths_query=end_q,
                actual_seq_lengths_kv=end_kv,
            )

            if train_indexer and runs_indexer:
                tnd_query_mask = None
                if valid_end < plan.cu_ends[-1]:
                    local_valid = max(0, min(plan.local_end, valid_end) - plan.local_start)
                    if local_valid < sequence:
                        tnd_query_mask = torch.arange(sequence, device=q_tnd.device) < local_valid
                loss = (
                    indexer_kl_loss(
                        q_tnd,
                        k_tnd,
                        qi_tnd,
                        ki_tnd,
                        w_tnd,
                        indices_tnd,
                        maximum,
                        total,
                        self.scaling,
                        qr_tnd,
                        kr_tnd,
                        actual_seq_qlen=end_q,
                        actual_seq_klen=end_kv,
                        total_tokens=total_tokens,
                        query_mask=tnd_query_mask,
                    )
                    * coefficient
                )
                self.indexer_loss = loss.detach()
                sfa_out = attach_indexer_loss(sfa_out, loss, self.indexer_backward_scale * cp_world_size)

            sfa_out_bsnd = sfa_out.unsqueeze(0)
            output = (
                einsum("bsgd,grd->bsgr", sfa_out_bsnd, w_uv)
                if use_fused
                else torch.einsum("bshr,hvr->bshv", sfa_out_bsnd, w_uv)
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Looped cycles require Top-K indices from the first cycle.")
            indices = prev_topk_indices
            prefix_latent, prefix_key_rope = loop_prefix_key_values
            local_cmp_packed = torch.cat((prefix_latent.squeeze(1), prefix_key_rope.squeeze(1)), dim=-1)
            ori_all, cu_q, cu_ori = gather_tnd_prefix_kv(runtime, local_kv_packed, halo_only=True)
            cmp_all, _, cu_cmp = gather_tnd_prefix_kv(runtime, local_cmp_packed, halo_only=False)
            ori_kv_tnd = ori_all[:, : self.kv_lora_rank].unsqueeze(1).contiguous()
            ori_r_tnd = ori_all[:, self.kv_lora_rank :].unsqueeze(1).contiguous()
            cmp_kv_tnd = cmp_all[:, : self.kv_lora_rank].unsqueeze(1).contiguous()
            cmp_r_tnd = cmp_all[:, self.kv_lora_rank :].unsqueeze(1).contiguous()

            smla_out = dual_bank_sparse_flash_mla(
                q_tnd,
                ori_kv_tnd,
                cmp_kv_tnd,
                indices[0].unsqueeze(1).to(torch.int32).contiguous(),
                qr_tnd,
                ori_r_tnd,
                cmp_r_tnd,
                self.scaling,
                cmp_ratio=1,
                cu_seqlens_q=cu_q,
                cu_seqlens_ori_kv=cu_ori,
                cu_seqlens_cmp_kv=cu_cmp,
                ori_win_left=self.window_size - 1,
                ori_win_right=0,
            )
            smla_out_bsnd = smla_out.unsqueeze(0)
            output = (
                einsum("bsgd,grd->bsgr", smla_out_bsnd, w_uv)
                if use_fused
                else torch.einsum("bshr,hvr->bshv", smla_out_bsnd, w_uv)
            )

        attn_output = self._project_output(output.reshape(1, sequence, -1).contiguous())
        return attn_output, None, indices, key_values


class Glm54DecoderLayer(hf.GlmLoopDecoderLayer):
    """Pass the actual execution slot to MoE, including during checkpoint recomputation."""

    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: object | None = None,
        use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        *,
        _defer_mlp_add: bool = False,
        **kwargs: object,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Carry unrounded addends within a region and materialize the residual before loop gates."""
        token = _glm54_slot.set(kwargs.get("loop_cache_idx"))
        try:
            if not self.use_fused_add_norm:
                return super().forward(
                    hidden_states, attention_mask, position_ids, cache, use_cache,
                    position_embeddings, prev_topk_indices, **kwargs,
                )
            normalized, residual = self.input_layernorm(hidden_states, return_residual=True)
            update, _, indices, key_values = self.self_attn(
                normalized,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )
            normalized, residual = self.post_attention_layernorm((update, residual), return_residual=True)
            update = self.mlp(normalized)
            if _defer_mlp_add and not self.ends_region:
                return (update, residual), indices, key_values
            return residual + update, indices, key_values
        finally:
            _glm54_slot.reset(token)

    def __init__(self, config: GlmLoopTextConfig, layer_idx: int, indexer_backward_scale: float = 1.0) -> None:
        super().__init__(config, layer_idx)
        self.use_fused_add_norm = getattr(config, "use_fused_add_norm", True)
        prelude = config.loop_prelude_layers
        self.ends_region = layer_idx + 1 in (prelude, prelude + config.loop_layers)
        self.input_layernorm = Glm54FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Glm54FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Glm54Attention(config, layer_idx, indexer_backward_scale)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = Glm54MoE(config)
        else:
            self.mlp = Glm54MLP(config)


def _classify_bsnd_attention_mask(attention_mask: object) -> tuple[bool, torch.Tensor | None]:
    """Classify a BSND attention_mask into ``(is_pure_causal_or_right_pad, query_mask_if_padded)``.

    Returns ``(True, None)`` when ``attention_mask`` is ``None`` or all-1 (zero overhead),
    ``(True, mask_bool)`` when it is strictly right-aligned padding (no 0 -> 1 transition),
    and ``(False, None)`` otherwise (e.g. left padding, interior holes, or 4D masks).
    """
    if attention_mask is None:
        return True, None
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        return False, None
    mask_bool = attention_mask.bool()
    if mask_bool.shape[1] > 1 and bool((~mask_bool[:, :-1] & mask_bool[:, 1:]).any().item()):
        return False, None
    if bool(mask_bool.all().item()):
        return True, None
    return True, mask_bool


class Glm54TextModel(hf.GlmLoopTextModel):
    """GLM54 text backbone whose forward (prelude / looped cycles / coda) is inherited from HF."""

    def __init__(self, config: GlmLoopTextConfig, indexer_backward_scale: float = 1.0) -> None:
        # Initialize the HF base before assembling the custom decoder layers.
        hf.GlmLoopPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            Glm54DecoderLayer(config, layer_idx, indexer_backward_scale)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = Glm54FusedRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = hf.GlmLoopRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.effective_num_hidden_layers = config.effective_num_hidden_layers
        self.loop_damp_gates = nn.ModuleList(hf.GlmLoopDampGate(config) for _ in range(config.loop_cycles))
        self.cp_runtime = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        # In packed-TND mode, attention uses document-level cu_seqlens; skip dense [1, 1, S, S] mask creation.
        if self.cp_runtime is not None and self.cp_runtime.plan is not None:
            dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
            dtype = inputs_embeds.dtype if inputs_embeds is not None else torch.bfloat16
            dummy = torch.empty((0,), dtype=dtype, device=dev)
            attention_mask = {"indexed_attention": dummy, "sliding_attention": dummy}
        # When attention_mask is None, all-1, or pure right-aligned padding (left-1 right-0),
        # causal attention on valid tokens never attends to trailing pad keys.
        else:
            is_pure_causal, bsnd_query_mask = _classify_bsnd_attention_mask(attention_mask)
            if is_pure_causal:
                kwargs["_pure_causal_mask"] = True
                if bsnd_query_mask is not None:
                    kwargs["_bsnd_query_mask"] = bsnd_query_mask
                else:
                    # All-1 2D mask is identical to None; normalize so HF avoids 2D pad mask work.
                    attention_mask = None
                # Skip dense [1, 1, S, S] HF mask creation only when every layer/cycle will take
                # the accelerator CATLASS SFA/SMLA path (which never reads attention_mask or
                # loop_window_mask). Otherwise keep the HF masks so fallback eager attention works.
                if cache is None and not kwargs.get("use_cache", False):
                    bsz, seq_len = inputs_embeds.shape[:2] if inputs_embeds is not None else input_ids.shape[:2]
                    dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
                    in_dtype = inputs_embeds.dtype if inputs_embeds is not None else self.embed_tokens.weight.dtype
                    index_topk = getattr(self.config, "index_topk", 2048)
                    loop_cycles = getattr(self.config, "loop_cycles", 1)
                    smla_compatible = loop_cycles <= 1 or (
                        seq_len == 16384
                        and getattr(self.config, "num_attention_heads", None) == 64
                        and getattr(self.config, "kv_lora_rank", None) == 512
                    )
                    can_skip_4d_mask = (
                        dev.type != "cpu"
                        and bsz == 1
                        and in_dtype == torch.bfloat16
                        and min(index_topk, seq_len) <= 2048
                        and seq_len <= 16384
                        and smla_compatible
                    )
                    if can_skip_4d_mask:
                        dummy = torch.empty((0,), dtype=torch.bfloat16, device=dev)
                        attention_mask = {"indexed_attention": dummy, "sliding_attention": dummy}
        # HF hidden-state collectors and reentrant checkpointing require tensor boundaries.
        collect = kwargs.get("output_hidden_states", getattr(self.config, "output_hidden_states", False))
        kwargs["_defer_mlp_add"] = not collect and not (self.training and self.gradient_checkpointing)
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


def _scatter_mm_embeds(inputs_embeds: torch.Tensor, mask: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """Bit-exact replacement for masked_scatter avoiding aclnnMaskedSelect D2H sync in backward."""
    token_mask = mask[..., 0].reshape(-1)
    pos = torch.nonzero(token_mask, as_tuple=False).squeeze(-1)
    flat = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
    out = flat.index_copy(0, pos, features.to(flat.device, flat.dtype))
    return out.view_as(inputs_embeds)


class Glm54Model(hf.GlmLoopModel):
    """Use HF's multimodal forward with the Turbo text model, Turbo vision tower, and sync-free mm scatter."""

    def __init__(self, config: GlmLoopConfig, indexer_backward_scale: float = 1.0) -> None:
        hf.GlmLoopPreTrainedModel.__init__(self, config)
        self.visual = Glm54VisionModel._from_config(config.vision_config)
        self.language_model = Glm54TextModel._from_config(
            config.text_config, indexer_backward_scale=indexer_backward_scale
        )
        self.rope_deltas = None
        self.cp_runtime = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        mm_encoder_outputs: dict | None = None,
        **kwargs: object,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
            )
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        tnd_vision_plan = (
            self.cp_runtime.shared.get("vision_plan")
            if self.cp_runtime is not None and self.cp_runtime.plan is not None
            else None
        )
        if tnd_vision_plan is not None:
            inputs_embeds = merge_local_vision_embeds(
                self, inputs_embeds, pixel_values, image_grid_thw, tnd_vision_plan, **kwargs
            )
            if position_ids is None:
                raise RuntimeError("GLM54 packed-TND expects precomputed per-document 3D position_ids.")
            return self.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **kwargs
            )
        if mm_encoder_outputs.get("video") is None and pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **kwargs
            )
        if mm_encoder_outputs.get("image") is not None:
            image_embeds = mm_encoder_outputs["image"].pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=image_embeds)
            if inputs_embeds.device.type != "cpu":
                inputs_embeds = _scatter_mm_embeds(inputs_embeds, image_mask, image_embeds)
            else:
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        if mm_encoder_outputs.get("video") is not None:
            video_embeds = mm_encoder_outputs["video"].pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds, video_features=video_embeds)
            if inputs_embeds.device.type != "cpu":
                inputs_embeds = _scatter_mm_embeds(inputs_embeds, video_mask, video_embeds)
            else:
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        if position_ids is None:
            if (
                mm_token_type_ids is None
                and input_ids is not None
                and (image_grid_thw is not None or video_grid_thw is not None)
            ):
                mm_token_type_ids = infer_mm_token_type_ids(self, input_ids)
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
            )
        return self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


@dataclass
class Glm54CausalLMOutputWithPast(hf.GlmLoopCausalLMOutputWithPast):
    """Include the detached per-layer Indexer KL sum without adding it to LM loss."""

    indexer_loss: torch.Tensor | None = None


class Glm54ForConditionalGeneration(hf.GlmLoopForConditionalGeneration):
    """Native FSDPTurbo training model with fused NPU operators and optional Indexer KL loss."""

    def __init__(self, config: GlmLoopConfig, indexer_backward_scale: float = 1.0) -> None:
        hf.GlmLoopPreTrainedModel.__init__(self, config)
        self.model = Glm54Model(config, indexer_backward_scale)
        text_config = config.text_config
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
        self.router_aux_loss_coef = getattr(text_config, "router_aux_loss_coef", 0.001)
        self.num_experts = text_config.n_routed_experts
        self.num_experts_per_tok = text_config.num_experts_per_tok
        swap_fused_rms_norm(self.model.language_model)
        swap_fused_rms_norm(self.model.visual)
        self.tnd_context_parallel = None
        self.post_init()

    def set_tnd_context_parallel(self, runtime) -> list[Glm54Attention]:
        """Bind a packed-TND KV-AllGather runtime across the model and all attention layers."""
        self.tnd_context_parallel = runtime
        self.model.cp_runtime = runtime
        self.model.language_model.cp_runtime = runtime
        driven: list[Glm54Attention] = []
        for layer in self.model.language_model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None and hasattr(layer, "_checkpoint_wrapped_module"):
                attn = getattr(layer._checkpoint_wrapped_module, "self_attn", None)
            if attn is not None:
                attn.cp_runtime = runtime
                driven.append(attn)
        return driven

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, object] | None = None,
        loss_ctx: object | None = None,
        **kwargs: object,
    ) -> Glm54CausalLMOutputWithPast:
        """Compute multimodal LM loss while attention outputs carry their scaled Indexer KL gradient."""
        # Drop collator-only metadata (e.g. LLaMA-Factory MultiModalDataCollatorForSeq2Seq) in BSND mode.
        kwargs.pop("rope_deltas", None)
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            output_router_logits=output_router_logits,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        runtime = getattr(self, "tnd_context_parallel", None)
        is_tnd = runtime is not None and runtime.plan is not None
        if not is_tnd and labels is not None and isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            labels = labels.masked_fill(~attention_mask.to(device=labels.device, dtype=torch.bool), -100)
        if loss_ctx is not None and labels is not None:
            logits = None
            loss = self.lm_head(hidden, loss_ctx)
        else:
            logits = self.lm_head(hidden)
            loss = None
            if labels is not None:
                if is_tnd:
                    loss = runtime.loss(logits, labels)
                else:
                    loss = self.loss_function(
                        logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
                    )
        aux_loss = None
        if output_router_logits:
            aux_loss = hf.load_balancing_loss_func(
                outputs.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask
            )
            if labels is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        indexer_losses = []
        for layer in self.model.language_model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None and hasattr(layer, "_checkpoint_wrapped_module"):
                attn = getattr(layer._checkpoint_wrapped_module, "self_attn", None)
            if attn is not None and attn.indexer_loss is not None:
                indexer_losses.append(attn.indexer_loss)
        indexer_loss = torch.stack(indexer_losses).sum() if indexer_losses else None
        runtime = getattr(self, "tnd_context_parallel", None)
        if (
            indexer_loss is not None
            and runtime is not None
            and runtime.plan is not None
            and runtime.plan.world_size > 1
        ):
            indexer_loss = all_reduce_cp_scalar_detached(indexer_loss, runtime.group)
        return Glm54CausalLMOutputWithPast(  # pylint: disable=unexpected-keyword-arg
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            rope_deltas=self.model.rope_deltas,
            indexer_loss=indexer_loss,
        )


__all__ = ["Glm54CausalLMOutputWithPast", "Glm54ForConditionalGeneration", "swap_fused_rms_norm"]
