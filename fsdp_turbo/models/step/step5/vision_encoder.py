# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

# Copyright 2025 The StepFun and HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Trainable Step-5 perception encoder with released checkpoint names."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from .configuration import Step5VisionConfig


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    paired = tensor.reshape(*tensor.shape[:-1], -1, 2)
    first, second = paired.unbind(dim=-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


def _apply_rotary(freqs: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    rotary_width = freqs.shape[-1]
    if rotary_width > tensor.shape[-1]:
        raise ValueError("Vision RoPE width exceeds the attention head dimension")
    rotated = tensor[..., :rotary_width]
    rotated = rotated * freqs.cos() + _rotate_half(rotated) * freqs.sin()
    return torch.cat((rotated, tensor[..., rotary_width:]), dim=-1).to(tensor.dtype)


class EncoderRope2D(nn.Module):
    """Cacheable interleaved 2D rotary embedding."""

    def __init__(
        self,
        dim: int,
        max_grid_height: int,
        max_grid_width: int,
        use_cls_token: bool = False,
        theta: float = 10000.0,
        theta_rescale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_grid_height = max_grid_height
        self.max_grid_width = max_grid_width
        self.use_cls_token = use_cls_token
        self.theta = theta * theta_rescale_factor ** (dim / (dim - 2))
        self.register_buffer("freqs_cache", self._compute_2d_freqs(), persistent=False)
        self._cache_signature = None

    def reset_step5_parameters(self) -> None:
        """Rebuild the non-persistent cache after meta-device materialization."""
        self.freqs_cache = self._compute_2d_freqs(self.freqs_cache.device).to(self.freqs_cache.dtype)
        self._cache_signature = None

    def _compute_2d_freqs(self, device=None) -> torch.Tensor:
        half_dim = self.dim // 2
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, half_dim, 2, device=device, dtype=torch.float32) / half_dim))
        rows = torch.arange(self.max_grid_height, device=device, dtype=torch.float32)
        cols = torch.arange(self.max_grid_width, device=device, dtype=torch.float32)
        if self.use_cls_token:
            rows = rows + 1
            cols = cols + 1
        row_freqs = torch.outer(rows, inv_freq).repeat_interleave(2, dim=-1)
        col_freqs = torch.outer(cols, inv_freq).repeat_interleave(2, dim=-1)
        row_freqs = row_freqs[:, None].expand(-1, self.max_grid_width, -1)
        col_freqs = col_freqs[None, :].expand(self.max_grid_height, -1, -1)
        freqs = torch.cat((col_freqs, row_freqs), dim=-1).flatten(0, 1)
        if self.use_cls_token:
            freqs = torch.cat((torch.zeros_like(freqs[:1]), freqs), dim=0)
        return freqs[None, None]

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, grid_hw: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply cached two-dimensional rotary position embeddings."""
        height, width = grid_hw
        if not (0 < height <= self.max_grid_height and 0 < width <= self.max_grid_width):
            raise ValueError(f"RoPE grid {grid_hw} exceeds {(self.max_grid_height, self.max_grid_width)}")
        signature = (query.device, query.dtype)
        if self._cache_signature != signature or self.freqs_cache.numel() == 0:
            self.freqs_cache = self._compute_2d_freqs(query.device).to(query.dtype)
            self._cache_signature = signature
        if (height, width) == (self.max_grid_height, self.max_grid_width):
            freqs = self.freqs_cache
        else:
            rows = torch.arange(height, device=query.device).view(-1, 1)
            cols = torch.arange(width, device=query.device).view(1, -1)
            positions = (rows * self.max_grid_width + cols).flatten()
            if self.use_cls_token:
                positions = torch.cat((positions.new_zeros(1), positions + 1))
            freqs = self.freqs_cache.index_select(2, positions)
        return _apply_rotary(freqs, query), _apply_rotary(freqs, key)


class EncoderLayerScale(nn.Module):
    def __init__(self, dim: int, initial_value: float) -> None:
        super().__init__()
        self.initial_value = initial_value
        self.gamma = nn.Parameter(torch.full((dim,), initial_value))

    def reset_step5_parameters(self) -> None:
        """Restore the configured scale after parameter materialization."""
        nn.init.constant_(self.gamma, self.initial_value)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Scale each hidden feature."""
        return hidden_states * self.gamma


class EncoderMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str) -> None:
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.act_fn = ACT2FN[hidden_act]
        self.c_proj = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act_fn(self.c_fc(hidden_states)))


class EncoderVisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        max_grid_height: int,
        max_grid_width: int,
        use_cls_token: bool,
        use_rope2d: bool,
        rope_theta: float = 10000.0,
        rope_theta_rescale_factor: float = 1.0,
        rope_freqs_for: str = "lang",
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("Vision hidden size must be divisible by the head count")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        if use_rope2d and self.head_dim % 4:
            raise ValueError("2D RoPE requires a head dimension divisible by four")
        if rope_freqs_for != "lang":
            raise ValueError("Only rope_freqs_for='lang' is supported")
        self.scale = self.head_dim**-0.5
        self.in_proj_weight = nn.Parameter(torch.empty(hidden_size * 3, hidden_size))
        self.in_proj_bias = nn.Parameter(torch.empty(hidden_size * 3))
        nn.init.normal_(self.in_proj_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.in_proj_bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.rope = (
            EncoderRope2D(
                self.head_dim,
                max_grid_height,
                max_grid_width,
                use_cls_token,
                rope_theta,
                rope_theta_rescale_factor,
            )
            if use_rope2d
            else None
        )

    def reset_step5_parameters(self) -> None:
        """Initialize the packed QKV projection."""
        nn.init.normal_(self.in_proj_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.in_proj_bias)

    def forward(self, hidden_states: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        """Run bidirectional attention over the image grid."""
        batch_size, sequence_length, hidden_size = hidden_states.shape
        query, key, value = F.linear(hidden_states, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        shape = (batch_size, sequence_length, self.num_heads, self.head_dim)
        query = query.view(shape).transpose(1, 2)
        key = key.view(shape).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)
        if self.rope is not None:
            query, key = self.rope(query, key, grid_hw)
        output = F.scaled_dot_product_attention(query, key, value, is_causal=False, scale=self.scale)
        return self.out_proj(output.transpose(1, 2).reshape(batch_size, sequence_length, hidden_size))


class EncoderVisionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        hidden_act: str,
        layer_norm_eps: float,
        ls_init_value: float | None,
        max_grid_height: int,
        max_grid_width: int,
        use_cls_token: bool,
        use_rope2d: bool,
        rope_kwargs: dict,
    ) -> None:
        super().__init__()
        self.attn = EncoderVisionAttention(
            hidden_size,
            num_heads,
            max_grid_height,
            max_grid_width,
            use_cls_token,
            use_rope2d,
            **rope_kwargs,
        )
        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = EncoderMLP(hidden_size, int(hidden_size * mlp_ratio), hidden_act)
        self.ls_1 = EncoderLayerScale(hidden_size, ls_init_value) if ls_init_value is not None else nn.Identity()
        self.ls_2 = EncoderLayerScale(hidden_size, ls_init_value) if ls_init_value is not None else nn.Identity()

    def forward(self, hidden_states: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        hidden_states = hidden_states + self.ls_1(self.attn(self.ln_1(hidden_states), grid_hw))
        return hidden_states + self.ls_2(self.mlp(self.ln_2(hidden_states)))


class EncoderVisionTransformer(nn.Module):
    def __init__(self, config: Step5VisionConfig, grid_size: int) -> None:
        super().__init__()
        rope_kwargs = {
            "rope_theta": getattr(config, "rope_theta", 10000.0),
            "rope_theta_rescale_factor": getattr(config, "rope_theta_rescale_factor", 1.0),
            "rope_freqs_for": getattr(config, "rope_freqs_for", "lang"),
        }
        self.resblocks = nn.ModuleList(
            EncoderVisionBlock(
                config.width,
                config.heads,
                config.mlp_ratio,
                config.hidden_act,
                config.layer_norm_eps,
                config.ls_init_value,
                grid_size,
                grid_size,
                config.use_cls_token,
                config.use_rope2d,
                rope_kwargs,
            )
            for _ in range(config.layers)
        )

    def forward(self, hidden_states: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        for block in self.resblocks:
            hidden_states = block(hidden_states, grid_hw)
        return hidden_states


class Step5VisionEncoder(nn.Module):
    """Released Step-5 vision tower, including its two convolutional downsamplers."""

    def __init__(self, config: Step5VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.width
        self.patch_size = config.patch_size
        self.image_size = config.image_size
        self.use_cls_token = config.use_cls_token
        self.use_abs_posemb = config.use_abs_posemb
        self.conv1 = nn.Conv2d(
            config.num_channels,
            config.width,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = nn.LayerNorm(config.width, eps=config.layer_norm_eps) if config.use_ln_pre else nn.Identity()
        self.ln_post = nn.LayerNorm(config.width, eps=config.layer_norm_eps) if config.use_ln_post else nn.Identity()
        self.posemb_grid_size = config.image_size // config.patch_size
        if self.use_cls_token:
            self.class_embedding = nn.Parameter(torch.empty(config.width))
            nn.init.normal_(self.class_embedding, mean=0.0, std=config.width**-0.5)
        else:
            self.register_parameter("class_embedding", None)
        if self.use_abs_posemb:
            self.positional_embedding = nn.Parameter(
                torch.empty(int(self.use_cls_token) + self.posemb_grid_size**2, config.width)
            )
            nn.init.normal_(self.positional_embedding, mean=0.0, std=config.width**-0.5)
        else:
            self.register_parameter("positional_embedding", None)
        self.transformer = EncoderVisionTransformer(config, self.posemb_grid_size)
        self.vit_downsampler1 = nn.Conv2d(config.width, config.width * 2, 3, stride=2, padding=1)
        self.vit_downsampler2 = nn.Conv2d(config.width * 2, config.width * 4, 3, stride=2, padding=1)

    def reset_step5_parameters(self) -> None:
        """Initialize class and absolute-position embeddings when present."""
        std = self.config.width**-0.5
        if self.class_embedding is not None:
            nn.init.normal_(self.class_embedding, mean=0.0, std=std)
        if self.positional_embedding is not None:
            nn.init.normal_(self.positional_embedding, mean=0.0, std=std)

    def sample_abs_posemb(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """Interpolate absolute positions for the requested image grid."""
        if (grid_h, grid_w) == (self.posemb_grid_size, self.posemb_grid_size):
            return self.positional_embedding.unsqueeze(0)
        position = self.positional_embedding
        if self.use_cls_token:
            cls_position, position = position[:1], position[1:]
        position = position.view(1, self.posemb_grid_size, self.posemb_grid_size, -1).permute(0, 3, 1, 2)
        position = F.interpolate(position, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        position = position.permute(0, 2, 3, 1).reshape(-1, self.hidden_size)
        if self.use_cls_token:
            position = torch.cat((cls_position, position), dim=0)
        return position.unsqueeze(0)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images as spatial patch features."""
        if pixel_values.ndim != 4 or pixel_values.shape[1] != self.config.num_channels:
            raise ValueError("pixel_values must have shape [images, channels, height, width]")
        batch_size, _, height, width = pixel_values.shape
        if not batch_size or height % self.patch_size or width % self.patch_size:
            raise ValueError("Image dimensions must be positive multiples of patch_size")
        grid_hw = (height // self.patch_size, width // self.patch_size)
        hidden_states = self.conv1(pixel_values).flatten(2).transpose(1, 2)
        if self.use_cls_token:
            cls_token = self.class_embedding.view(1, 1, -1).expand(batch_size, -1, -1)
            hidden_states = torch.cat((cls_token, hidden_states), dim=1)
        if self.use_abs_posemb:
            hidden_states = hidden_states + self.sample_abs_posemb(*grid_hw)
        hidden_states = self.transformer(self.ln_pre(hidden_states), grid_hw)
        hidden_states = self.ln_post(hidden_states)
        return hidden_states[:, 1:] if self.use_cls_token else hidden_states


__all__ = ["EncoderVisionBlock", "Step5VisionEncoder"]
