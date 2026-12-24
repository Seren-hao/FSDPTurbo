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

import os
from dataclasses import dataclass
from functools import lru_cache, partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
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
from fsdp_turbo.models.glm.glm54.context_parallel import (
    all_reduce_cp_scalar_detached,
    gather_tnd_prefix_kv,
    infer_mm_token_type_ids,
    merge_local_vision_embeds,
)
from fsdp_turbo.ops.glm_indexer import (
    attach_indexer_loss,
    indexer_kl_loss,
    indexer_kl_loss_tnd,
    lightning_indexer,
    lightning_indexer_catlass,
    lightning_indexer_tnd,
    sparse_flash_attention_catlass,
    sparse_flash_attention_tnd,
    sparse_flash_mla_catlass,
    sparse_flash_mla_tnd_op,
)
from fsdp_turbo.ops.grouped_matmul import grouped_matmul
from fsdp_turbo.ops.moe import clamp_swiglu, permute, swiglu, unpermute
from fsdp_turbo.ops.einsum import einsum
from fsdp_turbo.models.glm.glm54.glm54_ops import (
    HAS_TORCH_NPU,
    HAS_TRITON,
    dual_swiglu,
    fused_bf16_to_fp32_linear,
    fused_dual_linear,
    fused_gate_up_swiglu,
    fused_idx_rope_hadamard,
    idx_partial_rope,
    split_partial_rope_bsnd,
)
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.rope import partial_rope, rope
from fsdp_turbo.ops.flash_attention import flash_attention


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
    if (
        query.device.type == "cpu"
        or any(t.dtype != torch.bfloat16 or t.shape[-1] > 512 for t in (query, key, value))
    ):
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


def _apply_partial_rope_bsnd(
    tensor: torch.Tensor, cosine_half: torch.Tensor, sine_half: torch.Tensor
) -> torch.Tensor:
    """Apply interleaved RoPE to the trailing rotary slice of a [B, S, H, D] tensor."""
    batch = tensor.shape[0]
    if batch == 1 and tensor.is_contiguous():
        return partial_rope(tensor, cosine_half[0], sine_half[0])
    chunks = [partial_rope(tensor[b : b + 1].contiguous(), cosine_half[b], sine_half[b]) for b in range(batch)]
    return torch.cat(chunks, dim=0)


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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.device.type == "cpu":
            return super().forward(hidden_states)
        weight = self.weight
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        return rms_norm(hidden_states, weight, self.variance_epsilon)


def swap_fused_rms_norm(root: nn.Module) -> int:
    """Replace eager GlmLoopRMSNorm modules in-place, sharing their weights."""
    replaced = 0
    for parent in list(root.modules()):
        for child_name, child in list(parent.named_children()):
            if type(child) is hf.GlmLoopRMSNorm:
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
    """Dense/shared MLP with fused SwiGLU and optional gate+up fusion on NPU."""

    def _can_fuse_gate_up(self, x: torch.Tensor) -> bool:
        return (
            HAS_TORCH_NPU
            and x.dtype == torch.bfloat16
            and x.device.type != "cpu"
            and self.gate_proj.bias is None
            and self.up_proj.bias is None
            and not isinstance(self.gate_proj.weight, DTensor)
            and not isinstance(self.up_proj.weight, DTensor)
            and self.gate_proj.weight.dtype == torch.bfloat16
            and self.up_proj.weight.dtype == torch.bfloat16
        )

    def input_projections(self, x: torch.Tensor):
        if x.device.type == "cpu":
            return (self.gate_proj(x), self.up_proj(x), 0)
        if self._can_fuse_gate_up(x):
            return (fused_gate_up_swiglu(x, self.gate_proj.weight, self.up_proj.weight), None, 3)
        if HAS_TRITON and x.dtype == torch.bfloat16:
            return (self.gate_proj(x), self.up_proj(x), 2)
        return (torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1), None, 1)

    def output_projection(self, proj) -> torch.Tensor:
        first, second, mode = proj
        if mode == 0:
            return self.down_proj(self.act_fn(first) * second)
        if mode == 2:
            return self.down_proj(dual_swiglu(first, second))
        if mode == 3:
            return self.down_proj(first)
        return self.down_proj(swiglu(first, dim=-1, fused=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cpu":
            return super().forward(x)
        if self._can_fuse_gate_up(x):
            return self.down_proj(fused_gate_up_swiglu(x, self.gate_proj.weight, self.up_proj.weight))
        if HAS_TRITON and x.dtype == torch.bfloat16:
            return self.down_proj(dual_swiglu(self.gate_proj(x), self.up_proj(x)))
        merged = torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)
        return self.down_proj(swiglu(merged, dim=-1, fused=True))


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
            counts = torch.histc(assignments.float(), bins=self.num_experts, min=0, max=self.num_experts - 1).to(torch.int64)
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
            return F.linear(self._apply_expert_activation(intermediate, use_fused_swiglu=False), down_proj.sum(dim=0)) * 0.0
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
            use_eager = (not fused) or on_cpu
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
            # Preserve exact HF FP32 routing multiplication & summation (avoid in-place bf16 truncation in unpermute_cpu).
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


class Glm54MoE(hf.GlmLoopMoE):
    """Assemble the grouped expert and optional fused shared expert subclasses."""

    def __init__(self, config: GlmLoopTextConfig) -> None:
        super().__init__(config)
        self.experts = Glm54Experts(config)
        self.shared_experts = Glm54MLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def _run_gate(self, hidden_states: torch.Tensor):
        if (
            HAS_TRITON
            and self.gate.router_dtype == "float32"
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type != "cpu"
        ):
            w = self.gate.weight
            if not isinstance(w, DTensor):
                flat_h = hidden_states.reshape(-1, self.gate.hidden_dim)
                if flat_h.shape[0] % 64 == 0 and flat_h.shape[1] % 256 == 0 and w.shape[0] in (16, 32, 64):
                    w_f32 = w if w.dtype == torch.float32 else w.float()
                    router_logits = fused_bf16_to_fp32_linear(flat_h, w_f32)
                    scores = router_logits.sigmoid()
                    topk_indices = (
                        (scores + self.gate.e_score_correction_bias)
                        .topk(self.gate.top_k, dim=-1, sorted=False)
                        .indices
                    )
                    topk_weights = scores.gather(1, topk_indices)
                    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
                    return router_logits, (topk_weights * self.gate.routed_scaling_factor).float(), topk_indices
        return self.gate(hidden_states)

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
            return routed + shared_output
        routed = self.experts(flat, topk_indices, topk_weights).view(*orig_shape)
        return routed + self.shared_experts(residuals)


class Glm54Indexer(hf.GlmLoopIndexer):
    """Retain differentiable Indexer inputs while detaching token selection."""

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
        if (
            HAS_TRITON
            and not on_cpu
            and batch == 1
            and self.head_dim == 128
            and self.qk_rope_head_dim == 64
            and query.dtype == torch.bfloat16
        ):
            cos_half = cos[0, :, :32]
            sin_half = sin[0, :, :32]
            if self.n_heads == 64:
                query_index = fused_idx_rope_hadamard(query, cos_half, sin_half)
                key_index = hadamard_fn(idx_partial_rope(key, cos_half, sin_half).squeeze(2)).unsqueeze(2)
            else:
                query_index = hadamard_fn(idx_partial_rope(query, cos_half, sin_half))
                key_index = hadamard_fn(idx_partial_rope(key, cos_half, sin_half).squeeze(2)).unsqueeze(2)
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
        if (
            HAS_TRITON
            and hidden_states.dtype == torch.bfloat16
            and not on_cpu
            and not isinstance(self.weights_proj.weight, DTensor)
            and self.weights_proj.weight.dtype == torch.float32
            and self.weights_proj.bias is None
            and (batch * sequence) % 64 == 0
            and hidden_states.shape[-1] % 256 == 0
            and self.weights_proj.weight.shape[0] in (16, 32, 64)
        ):
            weights = fused_bf16_to_fp32_linear(
                hidden_states.reshape(-1, hidden_states.shape[-1]), self.weights_proj.weight
            ).view(batch, sequence, -1)
        else:
            weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype))
        weights = weights * self.n_heads**-0.5 * self.softmax_scale
        return query_index, key_index, weights


class Glm54Attention(hf.GlmLoopAttention):
    """Expanded selected-support attention over the current cycle, prefixed by the cycle-0 KV bank when looping.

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
        self.compress_ratio = 1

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
        if (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type != "cpu"
            and self.q_a_proj.bias is None
            and self.kv_a_proj_with_mqa.bias is None
            and not isinstance(self.q_a_proj.weight, DTensor)
            and not isinstance(self.kv_a_proj_with_mqa.weight, DTensor)
            and self.q_a_proj.weight.dtype == torch.bfloat16
            and self.kv_a_proj_with_mqa.weight.dtype == torch.bfloat16
        ):
            qa_out, kva_out = fused_dual_linear(hidden_states, self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight)
            query_residual = self.q_a_layernorm(qa_out)
            query_bsnd = self.q_b_proj(query_residual).view(batch, sequence, -1, self.qk_head_dim)
            latent, key_rope_raw = kva_out.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        else:
            query_residual = self.q_a_layernorm(self.q_a_proj(hidden_states))
            query_bsnd = self.q_b_proj(query_residual).view(batch, sequence, -1, self.qk_head_dim)
            latent, key_rope_raw = self.kv_a_proj_with_mqa(hidden_states).split(
                [self.kv_lora_rank, self.qk_rope_head_dim], -1
            )
        latent = self.kv_a_layernorm(latent)
        key_rope_bsnd = key_rope_raw.view(batch, sequence, 1, self.qk_rope_head_dim)

        on_cpu = hidden_states.device.type == "cpu"
        use_fast_sfa_smla = (
            HAS_TRITON
            and not on_cpu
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
                query_nope, query_rope_bsnd = split_partial_rope_bsnd(query_bsnd, cos_half[0], sin_half[0])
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
                if not on_cpu:
                    indices, _ = lightning_indexer_catlass(query_index, key_index, weights, topk_count)
                else:
                    indices, _ = lightning_indexer(query_index, key_index, weights, topk_count)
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
        if use_catlass_sfa or use_catlass_smla:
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
                sfa_out, maximum, total = sparse_flash_attention_catlass(
                    absorbed_query_nope,
                    lat_4d,
                    qr_contig,
                    kr_contig,
                    _contig(indices.unsqueeze(2)),
                    self.scaling,
                )
                output = einsum("bsgd,grd->bsgr", sfa_out, w_uv)
            else:
                prefix_latent, prefix_key_rope = loop_prefix_key_values
                smla_out = sparse_flash_mla_catlass(
                    absorbed_query_nope,
                    lat_4d,
                    _contig(prefix_latent.transpose(1, 2)),
                    _contig(prev_topk_indices.unsqueeze(2).to(torch.int32)),
                    qr_contig,
                    kr_contig,
                    _contig(prefix_key_rope.transpose(1, 2)),
                    self.scaling,
                    1,
                )
                output = einsum("bsgd,grd->bsgr", smla_out, w_uv)
                maximum = total = None
        else:
            key, values = self._project_kv(latent, key_rope)
            blocked = None if attention_mask is None else attention_mask != 0
            if loop_prefix_key_values is None:
                excluded = _selected_support_mask(indices, sequence)
                if blocked is not None:
                    excluded = excluded | blocked
            else:
                if loop_window_mask is None:
                    raise ValueError("Looped cycles require the sliding-window mask over the cycle-0 KV bank.")
                prefix_key, prefix_values = self._project_kv(*loop_prefix_key_values)
                key = torch.cat((prefix_key, key), 1)
                values = torch.cat((prefix_values, values), 1)
                current = _selected_support_mask(prev_topk_indices, sequence)
                if blocked is not None:
                    current = current | blocked
                excluded = torch.cat((current, loop_window_mask != 0), -1)
            output, maximum, total = _eager_selected_attention(
                query_bsnd, key, values, excluded, self.scaling, need_stats=(train_indexer and runs_indexer)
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
        attn_output = self.o_proj(output.reshape(batch, sequence, -1).contiguous())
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
        if (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type != "cpu"
            and self.q_a_proj.bias is None
            and self.kv_a_proj_with_mqa.bias is None
            and not isinstance(self.q_a_proj.weight, DTensor)
            and not isinstance(self.kv_a_proj_with_mqa.weight, DTensor)
            and self.q_a_proj.weight.dtype == torch.bfloat16
            and self.kv_a_proj_with_mqa.weight.dtype == torch.bfloat16
        ):
            qa_out, kva_out = fused_dual_linear(hidden_states, self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight)
            query_residual = self.q_a_layernorm(qa_out)
            query_bsnd = self.q_b_proj(query_residual).view(1, sequence, -1, self.qk_head_dim)
            latent, key_rope_raw = kva_out.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        else:
            query_residual = self.q_a_layernorm(self.q_a_proj(hidden_states))
            query_bsnd = self.q_b_proj(query_residual).view(1, sequence, -1, self.qk_head_dim)
            latent, key_rope_raw = self.kv_a_proj_with_mqa(hidden_states).split(
                [self.kv_lora_rank, self.qk_rope_head_dim], -1
            )
        latent = self.kv_a_layernorm(latent)
        key_rope_bsnd = key_rope_raw.view(1, sequence, 1, self.qk_rope_head_dim)

        on_cpu = hidden_states.device.type == "cpu"
        use_fast_rope = (
            HAS_TRITON
            and not on_cpu
            and query_bsnd.shape[2] == 64
            and self.qk_nope_head_dim == 192
            and self.qk_rope_head_dim == 64
            and query_bsnd.dtype == torch.bfloat16
        )
        if not on_cpu:
            cos_half = cos[..., : cos.shape[-1] // 2]
            sin_half = sin[..., : sin.shape[-1] // 2]
            if use_fast_rope:
                query_nope, query_rope_bsnd = split_partial_rope_bsnd(query_bsnd, cos_half[0], sin_half[0])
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
                    indices_tnd, _ = lightning_indexer_tnd(
                        qi_tnd, ki_tnd, w_tnd, self.indexer.index_topk, end_q, end_kv
                    )
                indices = indices_tnd.unsqueeze(0)
            else:
                if prev_topk_indices is None:
                    raise ValueError("Shared or looped DSA attention requires Top-K indices from the first cycle.")
                indices = prev_topk_indices
                indices_tnd = indices[0]

            sfa_out, maximum, total = sparse_flash_attention_tnd(
                q_tnd,
                k_tnd,
                qr_tnd,
                kr_tnd,
                indices_tnd.unsqueeze(1).contiguous(),
                self.scaling,
                end_q,
                end_kv,
            )

            if train_indexer and runs_indexer:
                tnd_query_mask = None
                if valid_end < plan.cu_ends[-1]:
                    local_valid = max(0, min(plan.local_end, valid_end) - plan.local_start)
                    if local_valid < sequence:
                        tnd_query_mask = torch.arange(sequence, device=q_tnd.device) < local_valid
                loss = (
                    indexer_kl_loss_tnd(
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
                        end_q,
                        end_kv,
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

            smla_out = sparse_flash_mla_tnd_op(
                q_tnd,
                ori_kv_tnd,
                cmp_kv_tnd,
                indices[0].unsqueeze(1).to(torch.int32).contiguous(),
                qr_tnd,
                ori_r_tnd,
                cmp_r_tnd,
                self.scaling,
                cu_q,
                cu_ori,
                cu_cmp,
                cmp_ratio=1,
                ori_win_left=self.window_size - 1,
                ori_win_right=0,
            )
            smla_out_bsnd = smla_out.unsqueeze(0)
            output = (
                einsum("bsgd,grd->bsgr", smla_out_bsnd, w_uv)
                if use_fused
                else torch.einsum("bshr,hvr->bshv", smla_out_bsnd, w_uv)
            )

        attn_output = self.o_proj(output.reshape(1, sequence, -1).contiguous())
        return attn_output, None, indices, key_values


class Glm54DecoderLayer(hf.GlmLoopDecoderLayer):
    """Assemble optimized attention, dense MLP and experts without replacing the parent forward."""

    def __init__(self, config: GlmLoopTextConfig, layer_idx: int, indexer_backward_scale: float = 1.0) -> None:
        super().__init__(config, layer_idx)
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
        self.norm = hf.GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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
                    bsz, seq_len = (
                        inputs_embeds.shape[:2] if inputs_embeds is not None else input_ids.shape[:2]
                    )
                    dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
                    in_dtype = (
                        inputs_embeds.dtype
                        if inputs_embeds is not None
                        else self.embed_tokens.weight.dtype
                    )
                    index_topk = getattr(self.config, "index_topk", 2048)
                    loop_cycles = getattr(self.config, "loop_cycles", 1)
                    smla_compatible = loop_cycles <= 1 or (
                        seq_len == 16384
                        and getattr(self.config, "num_attention_heads", None) == 64
                        and getattr(self.config, "kv_lora_rank", None) == 512
                    )
                    if (
                        dev.type != "cpu"
                        and bsz == 1
                        and in_dtype == torch.bfloat16
                        and min(index_topk, seq_len) <= 2048
                        and seq_len <= 16384
                        and smla_compatible
                    ):
                        dummy = torch.empty((0,), dtype=torch.bfloat16, device=dev)
                        attention_mask = {"indexed_attention": dummy, "sliding_attention": dummy}
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


def _scatter_mm_embeds(
    inputs_embeds: torch.Tensor, mask: torch.Tensor, features: torch.Tensor
) -> torch.Tensor:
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
            if mm_token_type_ids is None and input_ids is not None and (
                image_grid_thw is not None or video_grid_thw is not None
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
        if (
            not is_tnd
            and labels is not None
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
        ):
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
        if indexer_loss is not None and runtime is not None and runtime.plan is not None and runtime.plan.world_size > 1:
            indexer_loss = all_reduce_cp_scalar_detached(indexer_loss, runtime.group)
        return Glm54CausalLMOutputWithPast(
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
