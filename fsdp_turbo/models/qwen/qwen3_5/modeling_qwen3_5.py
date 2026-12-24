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
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
"""Qwen3.5 model with portable core operators and the Turbo forward and loss."""

from collections.abc import Callable
from functools import partial
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from fsdp_turbo.distributed.context_parallel.batch import (
    cal_split_sizes,
    shard_fused_sequence_inputs,
    split_tensor_to_group,
)
from fsdp_turbo.distributed.context_parallel.communication import (
    gather_forward_split_backward,
    split_forward_gather_backward,
)
from fsdp_turbo.distributed.context_parallel.loss import cp_compute_lm_loss
from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import (
    get_ulysses_attention_fn,
    ulysses_context_parallel_attention,
)
from fsdp_turbo.modules.gated_delta_net import GatedDeltaNet, expand_gdn_heads
from fsdp_turbo.ops.causal_conv1d import causal_conv1d, causal_conv1d_update
from fsdp_turbo.ops.chunk_gated_delta_rule import chunk_gated_delta_rule
from fsdp_turbo.ops.fused_recurrent_gated_delta_rule import fused_recurrent_gated_delta_rule
from fsdp_turbo.ops.flash_attention.flash_attention import transformers_flash_attention
from fsdp_turbo.ops.registry import get_ops_backend_config
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.rope import rotary_mul
from ...utils import register_model

_cp_text_attention = partial(transformers_flash_attention)
_cp_text_attention._fsdp_turbo_flash_causal = True


def _attention_interface(implementation: str) -> Callable:
    if implementation == "flash_attention_2":
        return transformers_flash_attention
    return ALL_ATTENTION_FUNCTIONS.get_interface(implementation, hf.eager_attention_forward)


class Qwen3_5RMSNormGated(hf.Qwen3_5RMSNormGated):
    """Apply the norm-before-gate convention used by the training kernels."""

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Normalize and scale hidden states before applying the SiLU gate."""
        normalized = rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return normalized * F.silu(gate)


class Qwen3_5RMSNorm(hf.Qwen3_5RMSNorm):
    """Apply Qwen's 1 + weight scale through the common normalization operator."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states with the Qwen residual scale."""
        use_eager = hidden_states.device.type != "npu"
        weight = 1.0 + (self.weight.float() if use_eager else self.weight)
        return rms_norm(
            hidden_states,
            weight,
            self.eps,
            use_eager=use_eager,
        ).to(hidden_states.dtype)


class Qwen3_5GatedDeltaNet(hf.Qwen3_5GatedDeltaNet):
    """GDN computation with explicit convolution and recurrent cache state."""

    def __init__(self, config: "hf.Qwen3_5TextConfig", layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.cp_group = None
        self.gdn_qk_l2norm_mode = getattr(config, "gdn_qk_l2norm_mode", "fused")
        self.causal_conv1d_implementation = getattr(
            config,
            "causal_conv1d_implementation",
            "auto" if getattr(config, "use_fused_causal_conv1d", False) else "eager",
        )

    def causal_conv1d_fn(
        self,
        states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Run the configured convolution on the local Ulysses head shard."""
        output, _ = causal_conv1d(
            states.transpose(1, 2),
            weight.transpose(0, 1),
            bias=bias,
            activation=activation,
            head_num=(2 * self.num_k_heads + self.num_v_heads) // dist.get_world_size(self.cp_group),
            implementation=self.causal_conv1d_implementation,
        )
        return output.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Compute one GDN layer, retaining HF Cache continuation semantics."""
        if self.cp_group is not None:
            return GatedDeltaNet.forward(
                self,
                hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                ulysses_group=self.cp_group,
                **kwargs,
            )
        hidden_states = hf.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, sequence_length, _ = hidden_states.shape
        has_state = cache_params is not None and cache_params.has_previous_state(self.layer_idx, state_idx=0)
        decode = has_state and sequence_length == 1 and not cache_params.layers[self.layer_idx].record_past
        recurrent_state = cache_params.layers[self.layer_idx].recurrent_states[0] if has_state else None
        mixed_qkv = self.in_proj_qkv(hidden_states)
        gate = self.in_proj_z(hidden_states).reshape(batch_size, sequence_length, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
        cu_seqlens = kwargs.get("cu_seqlens")
        if cu_seqlens is not None:
            cu_seqlens = cu_seqlens.to(torch.int64)
        if decode:
            mixed_qkv, _ = causal_conv1d_update(
                mixed_qkv,
                cache_params.layers[self.layer_idx].conv_states[0],
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                implementation=self.causal_conv1d_implementation,
            )
        else:
            if cache_params is not None:
                mixed_qkv = cache_params.update_conv_state(
                    mixed_qkv.transpose(1, 2),
                    self.layer_idx,
                    conv_kernel_size=self.conv_kernel_size,
                ).transpose(1, 2)
            mixed_qkv, _ = causal_conv1d(
                mixed_qkv,
                self.conv1d.weight.squeeze(1).transpose(0, 1),
                self.conv1d.bias,
                activation=self.activation,
                cu_seqlens=cu_seqlens,
                head_num=2 * self.num_k_heads + self.num_v_heads,
                implementation=self.causal_conv1d_implementation,
            )
            mixed_qkv = mixed_qkv[:, -sequence_length:]
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, sequence_length, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, sequence_length, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, sequence_length, self.num_v_heads, self.head_v_dim)
        if self.num_v_heads != self.num_k_heads:
            repeats, remainder = divmod(self.num_v_heads, self.num_k_heads)
            ops = get_ops_backend_config()
            native_grouped_heads = (
                ops is not None
                and ops.chunk_gated_delta_rule == "ascendc"
                and "chunk_gated_delta_rule" not in ops.config.enable_fallback
                and cache_params is None
                and query.dtype == torch.bfloat16
                and self.head_k_dim == self.head_v_dim == 128
                and remainder == 0
                and 1 < repeats <= 4
            )
            if not native_grouped_heads:
                query = expand_gdn_heads(query, repeats)
                key = expand_gdn_heads(key, repeats)
        if decode:
            output, state = fused_recurrent_gated_delta_rule(
                query,
                key,
                value,
                decay,
                beta,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            output, state = chunk_gated_delta_rule(
                query,
                key,
                value,
                decay,
                beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                qk_l2norm_mode=self.gdn_qk_l2norm_mode,
            )
        if cache_params is not None:
            cache_params.update_recurrent_state(state, self.layer_idx)
        output = self.norm(output.reshape(-1, self.head_v_dim), gate.reshape(-1, self.head_v_dim))
        return self.out_proj(output.reshape(batch_size, sequence_length, -1))


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the configured prefix of Q/K and preserve non-rotary channels."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = rotary_mul(q_rot, cos, sin)
    k_embed = rotary_mul(k_rot, cos, sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class Qwen3_5Attention(hf.Qwen3_5Attention):
    """Text attention with explicit Turbo backend selection and Qwen gating."""

    def __init__(self, config: hf.Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.ulysses_group = None
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project Q/K/V, update KV cache, and apply gated attention."""
        if kwargs.get("position_ids") is not None and kwargs["position_ids"].ndim == 3:
            kwargs["position_ids"] = kwargs["position_ids"][0]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface = _attention_interface(self.config._attn_implementation)
        total_seq_len = query_states.shape[2]
        attention_kwargs = dict(
            attention_mask=attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            is_causal=True,
            **kwargs,
        )
        if self.ulysses_group is not None:
            attn_output, attn_weights = get_ulysses_attention_fn(_cp_text_attention, self.ulysses_group)(
                self,
                query_states,
                key_states,
                value_states,
                **attention_kwargs,
            )
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                total_seq_len=total_seq_len,
                seq_split_lens=None,
                **attention_kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vision RoPE in FP32 before restoring Q/K dtypes."""
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = rotary_mul(q, cos, sin)
    k_embed = rotary_mul(k, cos, sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen3_5VisionAttention(hf.Qwen3_5VisionAttention):
    """Packed bidirectional attention for independent image and video frames."""

    def __init__(self, config: hf.Qwen3_5VisionConfig) -> None:
        super().__init__(config)
        self.cp_group = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Attend within each sequence delimited by cumulative lengths."""
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        attention_interface = _attention_interface(self.config._attn_implementation)

        if self.cp_group is not None:
            backend = getattr(get_ops_backend_config(), "transformers_flash_attention", None)
            if hidden_states.device.type == "npu" and backend in (None, "ascendc"):
                kwargs.update(scatter_dim=2, gather_dim=1, input_layout="1TND")
            else:
                query_states = query_states.transpose(0, 1)
                key_states = key_states.transpose(0, 1)
                value_states = value_states.transpose(0, 1)
            attn_output, _ = ulysses_context_parallel_attention(
                partial(attention_interface, self),
                query_states.unsqueeze(0),
                key_states.unsqueeze(0),
                value_states.unsqueeze(0),
                ulysses_group=self.cp_group,
                total_seq_len=int(cu_seqlens[-1]),
                flash_attention=True,
                attention_mask=None,
                scaling=self.scaling,
                dropout=self.attention_dropout if self.training else 0.0,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                is_causal=False,
                **kwargs,
            )
        elif self.config._attn_implementation == "flash_attention_2":
            query_states = query_states.unsqueeze(0)
            key_states = key_states.unsqueeze(0)
            value_states = value_states.unsqueeze(0)

            # Flash Attention 2: Use cu_seqlens for variable length attention
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                total_seq_len=seq_length,
                input_layout="1TND",
                **kwargs,
            )
        else:
            query_states = query_states.transpose(0, 1).unsqueeze(0)
            key_states = key_states.transpose(0, 1).unsqueeze(0)
            value_states = value_states.transpose(0, 1).unsqueeze(0)

            # Other implementations: Process each chunk separately
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, self.num_heads * self.head_dim).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3_5DecoderLayer(hf.Qwen3_5DecoderLayer):
    """Decoder layer that assembles FSDPTurbo attention / GDN / MLP / norm sublayers."""

    def __init__(self, config, layer_idx):
        hf.GradientCheckpointingLayer.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        self.block_type = self.layer_type
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = hf.Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3_5TextModel(hf.Qwen3_5TextModel):
    """Text model that rebuilds decoder layers and final norm with FSDPTurbo subclasses."""

    def __init__(self, config: hf.Qwen3_5TextConfig) -> None:
        hf.Qwen3_5PreTrainedModel.__init__(self, config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = hf.Qwen3_5TextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.cp_group = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> hf.BaseModelOutputWithPast:
        """Shard the fused embeddings, mask and global M-RoPE positions before decoder execution."""
        if self.cp_group is not None:
            if past_key_values is not None or kwargs.get("cache_position") is not None or use_cache:
                raise NotImplementedError("Qwen3.5 CP does not support KV cache.")
            if any(
                kwargs.get(key) is not None
                for key in ("cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k", "seq_split_lens")
            ):
                raise NotImplementedError("Qwen3.5 CP does not support packed text sequences.")
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            if position_ids is None:
                positions = torch.arange(inputs_embeds.size(1), device=inputs_embeds.device)
                position_ids = positions.expand(inputs_embeds.size(0), -1)
            inputs_embeds, position_ids, attention_mask = shard_fused_sequence_inputs(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                group=self.cp_group,
                gather_backward=True,
            )
            input_ids, use_cache = None, False
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    @torch.no_grad()
    def _init_weights(self, module: nn.Module):
        """Preserve HF initialization guards and Tensor/DTensor layouts for GDN."""
        if isinstance(module, hf.Qwen3_5GatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(
                module.A_log,
                torch.empty_like(module.A_log, dtype=torch.float32).uniform_(0.01, 16).log_(),
            )
        else:
            super()._init_weights(module)


class Qwen3_5VisionBlock(hf.Qwen3_5VisionBlock):
    def __init__(self, config):
        hf.GradientCheckpointingLayer.__init__(self)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config)
        self.mlp = hf.Qwen3_5VisionMLP(config)


class Qwen3_5VisionModel(hf.Qwen3_5VisionModel):
    """Shard vision blocks and restore the merged tokens before multimodal fusion."""

    def __init__(self, config: hf.Qwen3_5VisionConfig) -> None:
        super().__init__(config)
        self.cp_group = None

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Unpack[TransformersKwargs]
    ) -> hf.BaseModelOutputWithPooling:
        """Keep global video frame boundaries while distributing the patch sequence."""
        if self.cp_group is None:
            return super().forward(hidden_states, grid_thw, **kwargs)

        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(indices) * weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = tuple(
            split_tensor_to_group(embedding, self.cp_group, dim=0)
            for embedding in self.rotary_pos_emb(hidden_states, position_ids)
        )
        size = dist.get_world_size(self.cp_group)
        sequence_length = hidden_states.size(0)
        patch_sizes = cal_split_sizes(sequence_length, size)
        hidden_states = split_forward_gather_backward(hidden_states, self.cp_group, dim=0, split_sizes=patch_sizes)
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_sizes = cal_split_sizes(sequence_length // self.spatial_merge_unit, size)
        patches = hidden_states
        if sequence_length % (self.spatial_merge_unit * size):
            patches = gather_forward_split_backward(patches, self.cp_group, dim=0, gather_sizes=patch_sizes)
            patches = split_forward_gather_backward(
                patches, self.cp_group, dim=0, split_sizes=[count * self.spatial_merge_unit for count in merged_sizes]
            )
        merged = gather_forward_split_backward(self.merger(patches), self.cp_group, dim=0, gather_sizes=merged_sizes)
        return hf.BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=merged)


class Qwen3_5Model(hf.Qwen3_5Model):
    """Multimodal wrapper that assembles FSDPTurbo text and vision submodels."""

    def __init__(self, config):
        hf.Qwen3_5PreTrainedModel.__init__(self, config)
        self.visual = Qwen3_5VisionModel._from_config(config.vision_config)
        self.visual.blocks = nn.ModuleList(
            [Qwen3_5VisionBlock(config.vision_config) for _ in range(config.vision_config.depth)]
        )
        self.language_model = Qwen3_5TextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()


@register_model("qwen3_5")
class Qwen3_5ForConditionalGeneration(hf.Qwen3_5ForConditionalGeneration):
    """Dense Qwen3.5 with optional Ulysses training and chunk loss."""

    def __init__(self, config: hf.Qwen3_5Config) -> None:
        hf.Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.cp_group = None
        self.post_init()

    def configure_context_parallel(self, *, cp_group: dist.ProcessGroup, ulysses_group: dist.ProcessGroup) -> None:
        """Bind the CP and Ulysses groups provided by the trainer before FSDP wrapping."""
        if cp_group is None or ulysses_group is None:
            raise ValueError("Qwen3.5 CP requires explicit CP and Ulysses process groups.")
        text = self.config.text_config
        vision = self.config.vision_config
        if text._attn_implementation != "flash_attention_2" or vision._attn_implementation != "flash_attention_2":
            raise NotImplementedError("Qwen3.5 CP requires flash_attention_2 for both language and vision.")
        size = dist.get_world_size(cp_group)
        if dist.get_process_group_ranks(cp_group) != dist.get_process_group_ranks(ulysses_group):
            raise ValueError("The Ulysses group and CP group must have the same ranks in the same order.")
        if text.linear_num_key_heads % size or text.linear_num_value_heads % size:
            raise ValueError("GDN key/value heads must be divisible by the CP group size.")
        if text.num_attention_heads % size or vision.num_heads % size:
            raise ValueError("Language and vision attention heads must be divisible by the Ulysses group size.")
        self.cp_group = cp_group
        self.model.language_model.cp_group = cp_group
        for layer in self.model.language_model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.cp_group = cp_group
                layer.linear_attn.gdn_ulysses_only = getattr(self, "gdn_ulysses_only", False)
            else:
                layer.self_attn.ulysses_group = ulysses_group
        self.model.visual.cp_group = ulysses_group
        for block in self.model.visual.blocks:
            block.attn.cp_group = ulysses_group

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, hf.BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | hf.Qwen3_5CausalLMOutputWithPast:
        """Use the full sequence for chunk loss without materializing vocabulary logits."""
        if self.cp_group is not None:
            if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                raise NotImplementedError("Qwen3.5 CP requires all local logits (logits_to_keep=0).")
            if past_key_values is not None or kwargs.get("cache_position") is not None or kwargs.get("use_cache"):
                raise NotImplementedError("Qwen3.5 CP does not support KV cache.")
            kwargs["use_cache"] = False
        if input_ids is not None and position_ids is None and past_key_values is None:
            self.model.rope_deltas = None
        inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        chunk_loss_enabled = getattr(self, "enable_chunk_loss", False)
        if self.cp_group is None and not chunk_loss_enabled:
            return super().forward(**inputs, labels=labels, logits_to_keep=logits_to_keep)

        outputs = self.model(**inputs)
        logits = loss = None
        if chunk_loss_enabled:
            loss = self.lm_head(outputs.last_hidden_state, self.loss_function, labels)
        else:
            logits = self.lm_head(outputs.last_hidden_state)
            if labels is not None:
                loss = cp_compute_lm_loss(logits, labels, group=self.cp_group)
        return hf.Qwen3_5CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )


__all__ = ["Qwen3_5ForConditionalGeneration"]
