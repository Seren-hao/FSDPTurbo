# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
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


# SPDX-License-Identifier: Apache-2.0
# Adapted from ModelScope DiffSynth-Studio, revision 3093e5599430e5605054cd052631344ae4298891.
# Shared DiT components: Hugging Face Diffusers, transformer_qwenimage21.py.
# Adaptation: explicit model configuration, PyTorch SDPA, and activation checkpointing.

from contextlib import nullcontext
import math

import torch
from torch import nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from .configuration_qwenimage21 import QwenImage21Config


def apply_rotary_emb_qwen(
    x: torch.Tensor,
    freqs_cis: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
) -> torch.Tensor:
    """Apply rotary position embeddings to the projected attention states."""
    if use_real:
        cos, sin = freqs_cis
        cos = cos[None, None].to(x.device)
        sin = sin[None, None].to(x.device)

        if use_real_unbind_dim == -1:
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")

        return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

    x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(1)
    x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
    return x_out.type_as(x)


class QwenImage21TemporalTimesteps(nn.Module):
    def __init__(self, timestep_dim: int, max_period: int = 10000, time_factor: float = 1000.0):
        super().__init__()
        self.timestep_dim = timestep_dim
        self.max_period = max_period
        self.time_factor = time_factor

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = self.time_factor * timestep.float()
        half = self.timestep_dim // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(0, half, dtype=torch.float32) / half)
        args = timestep[:, None] * freqs[None].to(timestep.device)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(timestep.dtype)


class QwenImage21TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int, sample_proj_bias: bool = True):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=sample_proj_bias)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=sample_proj_bias)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        return self.linear_2(sample)


class QwenImage21TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)
        self.timestep_embedder = QwenImage21TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim, sample_proj_bias=False
        )

    def forward(self, timestep: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))


class QwenImage21RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return hidden_states * self.weight


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        rrms = torch.rsqrt(torch.mean(hidden_states**2, dim=-1, keepdim=True) + self.eps)
        return (hidden_states * rrms * (self.weight.float() + 1)).to(input_dtype)


class QwenImage21TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)


class QwenImage21SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.out(self.activation_fn(self.gate_layer(hidden_states)) * self.proj(hidden_states))


class QwenImage21AdaLayerNormContinuous(nn.Module):
    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
        modulation_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize tokens with shared or per-token timestep conditioning."""
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _select_modulation_rows(scale, target_token_mask, modulation_indices)
        return self.norm(hidden_states) * (1 + scale)


def _select_modulation_rows(params, target_token_mask, modulation_indices):
    if modulation_indices is not None:
        return params.index_select(0, modulation_indices).unsqueeze(0)
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)


def _qwenimage21_prefix_segments(image_ids: torch.Tensor, prefix_len: int) -> list[tuple[int, int, bool]]:
    prefix_ids = image_ids[:prefix_len].tolist()
    segments = []
    start = 0
    for index in range(1, prefix_len + 1):
        if index == prefix_len or prefix_ids[index] != prefix_ids[start]:
            segments.append((start, index, prefix_ids[start] < 0))
            start = index
    return segments


def _attention(query, key, value, attn_mask=None, *, is_causal=False):
    # Projection and cache layout is [B, S, H, D]; PyTorch SDPA takes [B, H, S, D].
    output = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=is_causal,
    )
    return output.transpose(1, 2)


class QwenImage21AttnProcessor:
    @staticmethod
    def _prepare_template_kv(attn, key, value, template_kv):
        template_key, template_value = template_kv
        if template_key.ndim != 4 or template_key.shape != template_value.shape:
            raise ValueError("Template K/V must have the same rank-4 shape.")
        if template_key.shape[2:] == (attn.heads, key.shape[-1]):
            pass
        elif template_key.shape[1] == attn.heads and template_key.shape[3] == key.shape[-1]:
            template_key = template_key.transpose(1, 2)
            template_value = template_value.transpose(1, 2)
        else:
            raise ValueError(f"Template K/V must be [B, S, H, D] or [B, H, S, D], got {tuple(template_key.shape)}.")
        if template_key.shape[0] == 1 and key.shape[0] > 1:
            template_key = template_key.expand(key.shape[0], -1, -1, -1)
            template_value = template_value.expand(value.shape[0], -1, -1, -1)
        elif template_key.shape[0] != key.shape[0]:
            raise ValueError("Template batch size does not match the attention batch size.")
        return (
            template_key.to(device=key.device, dtype=key.dtype),
            template_value.to(device=value.device, dtype=value.dtype),
        )

    def __call__(
        self,
        attn: "QwenImage21Attention",
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
        template_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        packed_ranges: list[tuple[int, int, int]] | None = None,
    ) -> torch.Tensor:
        """Apply block-causal attention within each independent packed sample."""
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query).to(value.dtype)
        key = attn.norm_k(key).to(value.dtype)

        if rotary_emb is not None:
            query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
            key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)

        decode = kv_cache is not None and "key" in kv_cache
        if kv_cache is not None:
            if decode:
                key = torch.cat([kv_cache["key"], key], dim=1)
                value = torch.cat([kv_cache["value"], value], dim=1)
            else:
                kv_cache["key"] = key[:, cache_write_slice].clone()
                kv_cache["value"] = value[:, cache_write_slice].clone()

        template_len = 0
        if template_kv is not None:
            template_key, template_value = self._prepare_template_kv(attn, key, value, template_kv)
            template_len = template_key.shape[1]
            # Prepended so each segment's key range stays a contiguous slice.
            key = torch.cat([template_key, key], dim=1)
            value = torch.cat([template_value, value], dim=1)
            if attention_mask is not None:
                attention_mask = F.pad(attention_mask, (template_len, 0), value=True)
            if key_valid is not None:
                key_valid = F.pad(key_valid, (template_len, 0), value=True)

        if packed_ranges is not None:
            outputs = []
            for start, target, end in packed_ranges:
                outputs.append(
                    _attention(
                        query[:, start:target],
                        key[:, start:target],
                        value[:, start:target],
                        is_causal=True,
                    )
                )
                outputs.append(_attention(query[:, target:end], key[:, start:end], value[:, start:end]))
            hidden_states = torch.cat(outputs, dim=1)
        elif decode:
            # Fast decode path with kv cache
            hidden_states = _attention(query, key, value, attn_mask=attention_mask)
        else:
            # Block-causal prefill via segmented SDPA, with bidirectional image blocks.
            if segments is None:
                raise RuntimeError("Segment metadata is required for split attention.")
            valid = None if key_valid is None else key_valid[:, None, None, :]
            prefix_len = segments[-1][1] if segments else 0
            outputs = []
            for start, end, is_text in segments:
                kv_end = end + template_len
                seg_mask = valid if valid is None else valid[..., :kv_end]
                if is_text:
                    seg_len = end - start
                    causal = torch.cat(
                        [
                            torch.ones(seg_len, start + template_len, dtype=torch.bool, device=query.device),
                            torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                        ],
                        dim=1,
                    )[None, None]
                    seg_mask = causal if seg_mask is None else seg_mask & causal
                outputs.append(_attention(query[:, start:end], key[:, :kv_end], value[:, :kv_end], attn_mask=seg_mask))
            outputs.append(_attention(query[:, prefix_len:], key, value, attn_mask=valid))
            hidden_states = torch.cat(outputs, dim=1)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class QwenImage21Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.inner_dim = heads * dim_head
        self.use_bias = False

        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=False), nn.Dropout(0.0)])
        self.norm_q = QwenImage21RMSNorm(dim_head, eps=eps)
        self.norm_k = QwenImage21RMSNorm(dim_head, eps=eps)
        self.processor = QwenImage21AttnProcessor()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.processor(self, hidden_states, **kwargs)


class QwenImage21TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = QwenImage21Attention(dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = QwenImage21SwiGLUFeedForward(hidden_size=dim, mlp_hidden_size=dim * mlp_ratio)

    def _modulate(
        self,
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
        modulation_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _select_modulation_rows(scale, target_token_mask, modulation_indices)
        gate = _select_modulation_rows(gate, target_token_mask, modulation_indices)
        return hidden_states * (1 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        target_token_mask: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
        template_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        packed_ranges: list[tuple[int, int, int]] | None = None,
        modulation_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply a DiT block with shared or sample-specific token modulation."""
        mod1, mod2 = modulation.chunk(2, dim=-1)

        img_modulated, img_gate1 = self._modulate(
            self.img_norm1(hidden_states), mod1, target_token_mask, modulation_indices
        )
        attn_output = self.attn(
            hidden_states=img_modulated,
            attention_mask=attention_mask,
            rotary_emb=rotary_emb,
            kv_cache=kv_cache,
            cache_write_slice=cache_write_slice,
            segments=segments,
            key_valid=key_valid,
            template_kv=template_kv,
            packed_ranges=packed_ranges,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output

        img_modulated2, img_gate2 = self._modulate(
            self.img_norm2(hidden_states),
            mod2,
            target_token_mask,
            modulation_indices,
        )
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)
        return hidden_states


class QwenImage21Rope(nn.Module):
    POSITIONS = 8192
    NEGATIVE_POSITIONS = 1024

    def __init__(self, theta: int, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

        pos_index = torch.arange(self.POSITIONS)
        neg_index = torch.arange(self.NEGATIVE_POSITIONS).flip(0) * -1 - 1
        self.freqs = [
            torch.cat([self.rope_params(pos_index, dim, theta), self.rope_params(neg_index, dim, theta)], dim=0)
            for dim in axes_dim
        ]

    def rope_params(self, index: torch.Tensor, dim: int, theta: int = 10000) -> torch.Tensor:
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)))
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """Construct bounded frame and centered spatial rotary coordinates."""
        self.freqs = [freq.to(device) for freq in self.freqs]

        frame_index, height_index, width_index = [], [], []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            # Centered spatial indices start at -ceil(size / 2).
            if max(height, width) > 2 * self.NEGATIVE_POSITIONS:
                raise ValueError(f"RoPE spatial position below {-self.NEGATIVE_POSITIONS} for grid {height}x{width}")
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            image_width_index.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        # The table tail contains negative coordinates, not longer positive positions.
        if frame_index and frame_index[-1] >= self.POSITIONS:
            raise ValueError(f"RoPE position {frame_index[-1]} exceeds maximum {self.POSITIONS - 1}")
        frame_index = torch.tensor(frame_index, dtype=torch.long, device=device)
        height_index = frame_index.clone()
        width_index = frame_index.clone()
        image_pad_mask = image_pad_mask.to(device=device)
        height_index[image_pad_mask] = torch.tensor(image_height_index, dtype=torch.long, device=device)
        width_index[image_pad_mask] = torch.tensor(image_width_index, dtype=torch.long, device=device)

        # NPU indexing does not support complex64. Keep each real/imaginary pair together.
        indices = (frame_index, height_index, width_index)
        pairs = [torch.view_as_real(freq)[index] for freq, index in zip(self.freqs, indices, strict=True)]
        return torch.view_as_complex(torch.cat(pairs, dim=-2))


class QwenImage21DiT(nn.Module):
    """Single-stream Qwen-Image 2.1 diffusion transformer with block-causal SDPA."""

    config_class = QwenImage21Config

    def __init__(self, config: QwenImage21Config) -> None:
        """Build the DiT layers described by the checkpoint configuration."""
        super().__init__()
        self.config = config
        self.out_channels = config.out_channels or config.in_channels
        self.inner_dim = config.num_attention_heads * config.attention_head_dim
        self.causal_condition = config.causal_condition

        self.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(config.axes_dims_rope))
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(embedding_dim=self.inner_dim)
        self.txt_in = QwenImage21TextProjection(config.context_in_dim, self.inner_dim, eps=config.eps)
        self.img_in = nn.Linear(config.in_channels * config.patch_size**2, self.inner_dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))
        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm_out = QwenImage21AdaLayerNormContinuous(self.inner_dim, self.inner_dim, eps=config.eps)
        self.proj_out = nn.Linear(self.inner_dim, config.patch_size**2 * self.out_channels, bias=False)

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return joint-stream image block IDs and the mask of the final image block."""
        image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
        block_lengths = [math.prod(shape) for shape in img_shapes]
        if sum(block_lengths) != image_positions.numel():
            raise ValueError(
                f"img_shapes accounts for {sum(block_lengths)} image tokens but image_pad_mask marks "
                f"{image_positions.numel()}."
            )

        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        block_ids = torch.repeat_interleave(
            torch.arange(len(block_lengths), device=image_pad_mask.device),
            torch.tensor(block_lengths, device=image_pad_mask.device),
        )
        image_ids[image_positions] = block_ids

        target_token_mask = torch.zeros_like(image_pad_mask)
        target_token_mask[image_positions[-block_lengths[-1] :]] = True
        return image_ids, target_token_mask

    @staticmethod
    def _run_block(block, recompute, offload, **inputs):
        if recompute:
            memory = torch.autograd.graph.save_on_cpu() if offload else nullcontext()
            with memory:
                return checkpoint(block, use_reentrant=False, **inputs)
        return block(**inputs)

    def _forward_packed(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        img_shapes,
        cu_seqlens,
        checkpoint_end,
        offload,
    ):
        sample_count = len(cu_seqlens) - 1
        if (
            sample_count < 1
            or any(not isinstance(offset, int) or isinstance(offset, bool) for offset in cu_seqlens)
            or cu_seqlens[0] != 0
        ):
            raise ValueError("Packed T2I requires integer boundaries starting at zero")
        if hidden_states.shape[0] != 1 or encoder_hidden_states.shape[0] != 1:
            raise ValueError("Packed T2I requires a physical batch size of one")
        if (
            timestep.shape != (sample_count,)
            or len(img_shapes) != sample_count
            or any(len(grids) != 1 for grids in img_shapes)
        ):
            raise ValueError("Packed T2I requires one timestep and one target grid per sample")
        shapes = [targets[0] for targets in img_shapes]
        image_lengths = [math.prod(shape) for shape in shapes]
        lengths = [end - start for start, end in zip(cu_seqlens, cu_seqlens[1:])]
        text_lengths = [length - image for length, image in zip(lengths, image_lengths, strict=True)]
        if (
            any(frames != 1 or height <= 0 or width <= 0 for frames, height, width in shapes)
            or min(text_lengths) <= 0
            or sum(text_lengths) != encoder_hidden_states.shape[1]
            or sum(image_lengths) != hidden_states.shape[1]
        ):
            raise ValueError("Packed T2I boundaries must match nonempty prompts and target image grids")

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)
        images = hidden_states.split(image_lengths, dim=1)
        prompts = encoder_hidden_states.split(text_lengths, dim=1)
        joint = torch.cat([tensor for pair in zip(prompts, images, strict=True) for tensor in pair], dim=1)

        device = hidden_states.device
        packed_ranges, rotary, conditioning_rows = [], [], []
        for sample, (start, end, text, shape) in enumerate(
            zip(cu_seqlens[:-1], cu_seqlens[1:], text_lengths, shapes, strict=True)
        ):
            target = start + text
            packed_ranges.append((start, target, end))
            positions = torch.arange(end - start, device="cpu")
            rotary.append(self.pos_embed([shape], positions >= text, device))
            conditioning_rows.extend([sample_count if self.causal_condition else sample] * text)
            conditioning_rows.extend([sample] * (end - target))

        timestep = timestep.to(hidden_states.dtype)
        if self.causal_condition:
            timestep = F.pad(timestep, (0, 1))
        temb = self.time_text_embed(timestep, hidden_states)
        rotary_emb = torch.cat(rotary, dim=0)
        modulation_indices = torch.tensor(conditioning_rows, dtype=torch.long, device=device)
        modulation = self.modulation(temb)
        for index, block in enumerate(self.transformer_blocks):
            joint = self._run_block(
                block,
                index < checkpoint_end,
                offload,
                hidden_states=joint,
                modulation=modulation,
                rotary_emb=rotary_emb,
                packed_ranges=packed_ranges,
                modulation_indices=modulation_indices,
            )
        targets = torch.cat([joint[:, target:end] for _, target, end in packed_ranges], dim=1)
        target_rows = torch.cat([modulation_indices[target:end] for _, target, end in packed_ranges])
        return self.proj_out(self.norm_out(targets, temb, modulation_indices=target_rows))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor | None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        kv_cache: list[dict[str, torch.Tensor]] | None = None,
        template_kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        controlnet: nn.Module | None = None,
        control_context: torch.Tensor | None = None,
        control_scale: float = 1.0,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        keep_activations_last_blocks: int = 0,
        cu_seqlens: list[int] | None = None,
    ) -> torch.Tensor:
        """Predict latent velocity for the joint stream or the cached target suffix.

        Samples in a batch must share the image layout described by the first
        ``img_shapes`` and ``img_mask`` entries. Unpacked inputs require positive
        single-frame grids and a target token count divisible by four. ControlNet
        and its context must be provided together. The per-block ``kv_cache`` is
        updated in place and requires causal conditioning with checkpointing disabled;
        incomplete caches must be cleared before prefill.

        Offload enables checkpointing independently. In both checkpointing modes,
        ``keep_activations_last_blocks`` excludes the final blocks from checkpointing.

        With ``cu_seqlens``, a single physical row holds unpadded T2I samples.
        Pass cumulative joint token counts (expanded image tokens plus text)
        on the host, one target grid and timestep per sample, and ``img_mask=None``.
        Latents and text embeddings are each concatenated in sample order.
        Packed output contains only image tokens in that order. Packed execution
        does not support conditioning images, auxiliary masks, KV caches or ControlNet.
        """
        checkpoint_enabled = use_gradient_checkpointing or use_gradient_checkpointing_offload
        if kv_cache is not None and checkpoint_enabled:
            raise ValueError("KV cache cannot be used with activation checkpointing")
        checkpoint_end = len(self.transformer_blocks) - keep_activations_last_blocks
        if not 0 <= checkpoint_end <= len(self.transformer_blocks):
            raise ValueError("keep_activations_last_blocks must be between zero and the DiT block count")
        if cu_seqlens is not None:
            if any(
                option is not None
                for option in (
                    img_mask,
                    encoder_hidden_states_mask,
                    kv_cache,
                    template_kv_cache,
                    controlnet,
                    control_context,
                )
            ):
                raise ValueError("Packed T2I requires unpadded samples and no image mask, KV caches or ControlNet")
            return self._forward_packed(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                cu_seqlens,
                checkpoint_end if checkpoint_enabled else 0,
                use_gradient_checkpointing_offload,
            )
        if img_mask is None:
            raise ValueError("img_mask is required for unpacked input")
        if (controlnet is None) != (control_context is None):
            raise ValueError("controlnet and control_context must be provided together")
        if not img_shapes or any(
            not sample or any(frames != 1 or height <= 0 or width <= 0 for frames, height, width in sample)
            for sample in img_shapes
        ):
            raise ValueError("Expected single-frame images with positive height and width")
        target_tokens = math.prod(img_shapes[0][-1])
        if target_tokens % 4:
            raise ValueError(f"Target image token count must be divisible by 4, got {target_tokens}")
        batch_size = hidden_states.shape[0]
        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        repeats = torch.where(img_mask, 4, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(batch_size, target_tokens // 4, encoder_hidden_states.shape[2]),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)
        image_ids, target_token_mask = self.build_token_metadata(image_pad_mask, img_shapes[0])

        timestep = timestep.to(hidden_states.dtype)
        if self.causal_condition:
            timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
            modulation_mask = target_token_mask
        else:
            modulation_mask = None
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)

        if kv_cache is not None and not self.causal_condition:
            raise ValueError(
                "kv_cache requires `causal_condition=True`; otherwise the condition prefix depends on the "
                "changing target latent across denoising steps."
            )
        if kv_cache is not None and len(kv_cache) != len(self.transformer_blocks):
            raise ValueError(
                f"kv_cache must contain one dictionary per transformer block; got {len(kv_cache)} for "
                f"{len(self.transformer_blocks)} blocks."
            )

        joint_key_valid = None
        if encoder_hidden_states_mask is not None:
            joint_key_valid = torch.ones(
                batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=hidden_states.device
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

        prefix_len = int((~target_token_mask).sum())
        is_decode = kv_cache is not None and any(kv_cache)
        if is_decode:
            expected = (batch_size, prefix_len, self.config.num_attention_heads, self.config.attention_head_dim)
            for layer, cache in enumerate(kv_cache):
                if any(
                    not isinstance(cache.get(name), torch.Tensor) or cache[name].shape != expected
                    for name in ("key", "value")
                ):
                    raise ValueError(
                        f"Inconsistent KV cache at layer {layer}: expected key and value of shape {expected}. "
                        "Clear all layers and run prefill again."
                    )
        cache_write_slice = None if is_decode or kv_cache is None else slice(0, prefix_len)
        segments = None
        if is_decode:
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
            attention_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :]
        else:
            attention_mask = None
            segments = _qwenimage21_prefix_segments(image_ids, prefix_len)

        control_hints = None
        if controlnet is not None:
            if kv_cache is not None:
                raise ValueError(
                    "The ControlNet branch recomputes its conditioning at every step, which is incompatible with the prefix KV cache."
                )
            control_hints = controlnet(
                joint_hidden_states,
                control_context,
                image_positions=target_token_mask,
                modulation=modulation,
                rotary_emb=rotary_emb,
                attention_mask=attention_mask,
                target_token_mask=modulation_mask,
                segments=segments,
                key_valid=joint_key_valid,
                control_scale=control_scale,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            )

        for index_block, block in enumerate(self.transformer_blocks):
            block_kv_cache = kv_cache[index_block] if kv_cache is not None else None
            block_template_kv = None if template_kv_cache is None else template_kv_cache.get(f"block_{index_block}")
            block_inputs = dict(
                hidden_states=joint_hidden_states,
                modulation=modulation,
                rotary_emb=rotary_emb,
                attention_mask=attention_mask,
                target_token_mask=modulation_mask,
                kv_cache=block_kv_cache,
                cache_write_slice=cache_write_slice,
                segments=segments,
                key_valid=joint_key_valid,
                template_kv=block_template_kv,
            )
            joint_hidden_states = self._run_block(
                block,
                checkpoint_enabled and index_block < checkpoint_end,
                use_gradient_checkpointing_offload,
                **block_inputs,
            )
            if control_hints is not None and index_block in control_hints:
                joint_hidden_states = joint_hidden_states + control_hints[index_block].to(
                    joint_hidden_states.device, joint_hidden_states.dtype
                )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        return self.proj_out(joint_hidden_states)
