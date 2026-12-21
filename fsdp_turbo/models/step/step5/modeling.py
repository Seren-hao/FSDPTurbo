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

"""Step5 multimodal model and its text decoder."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import torch
import torch.distributed as dist
from torch import nn
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils import ModelOutput
from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward, cp_compute_lm_loss
from fsdp_turbo.ops.registry import set_ops_backend_config

from .configuration import Step5Config, Step5VLConfig
from .context_parallel import _ShardMetadata, shard_step5_inputs
from .experts import _materialize_meta_buffers
from .initialization import Step5PreTrainedModel
from .layers import Step5DecoderLayer
from .normalization import Step5RMSNorm
from .runtime import _Step5AttentionMetadata, _prepare_attention_metadata, step5_rope_factors
from .vision_encoder import Step5VisionEncoder


@dataclass
class Step5CausalLMOutput(ModelOutput):
    """Step5 language-model output with an optional indexer auxiliary loss."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: object | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    aux_loss: torch.Tensor | None = None


def _decoder_layer_with_aux_loss(
    layer: Step5DecoderLayer,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    attention_metadata: _Step5AttentionMetadata | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(attention_metadata, _ShardMetadata):
        # Reentrant checkpointing detaches tensor arguments but preserves the shard metadata.
        position_ids = attention_metadata.position_ids
        attention_mask = attention_metadata.attention_mask
    hidden_states = layer(hidden_states, position_ids, attention_mask, attention_metadata)
    return hidden_states, layer.self_attn.aux_loss


class _Step5Decoder(Step5PreTrainedModel):
    """Run the Step5 text decoder with forward-local attention metadata."""

    def __init__(self, config: Step5Config, *, fused_experts: bool = False) -> None:
        super().__init__(config)
        set_ops_backend_config(config.ops)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Step5DecoderLayer(config, layer_idx, fused_experts=fused_experts)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = Step5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.cp_group: dist.ProcessGroup | None = None
        self.ulysses_group: dist.ProcessGroup | None = None
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs: object,
    ) -> BaseModelOutputWithPast | tuple:
        """Run the decoder and share input metadata across layers and their replay."""
        if kwargs:
            raise ValueError(f"Unsupported Step-5 model inputs: {', '.join(sorted(kwargs))}")
        if use_cache:
            raise ValueError("The FSDPTurbo Step-5 training model does not support KV cache inputs")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch_size, sequence_length = hidden_states.shape[:2]
        positions_generated = position_ids is None
        default_inputs = attention_mask is None and positions_generated
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, sequence_length, device=hidden_states.device, dtype=torch.long)
        if position_ids is None:
            position_ids = torch.arange(sequence_length, device=hidden_states.device).unsqueeze(0)
            position_ids = position_ids.expand(batch_size, -1)
        attention_metadata = None
        cache_rope = self.config.ops.get("rotary_mul") == "ascendc"
        if self.cp_group is not None:
            hidden_states, position_ids, attention_mask, attention_metadata = shard_step5_inputs(
                hidden_states,
                position_ids,
                attention_mask,
                positions_generated,
                self.cp_group,
                self.ulysses_group,
            )
        elif self.layers and (
            cache_rope
            or self.config.ops.get("flash_attention") == "ascendc"
            or any(layer.self_attn.is_sparse for layer in self.layers)
        ):
            if default_inputs:
                attention_metadata = _Step5AttentionMetadata(
                    attention_mask,
                    position_ids,
                    [sequence_length] * batch_size,
                    True,
                    True,
                    True,
                )
            else:
                attention_metadata = _prepare_attention_metadata(
                    attention_mask,
                    position_ids,
                    batch_size,
                    sequence_length,
                    positions_generated=positions_generated,
                )
        if attention_metadata is not None and cache_rope and not position_ids.requires_grad:
            factor_keys = set()
            sparse = self.config.sparse_config
            device = hidden_states.device
            for layer in self.layers:
                attn = layer.self_attn
                if attn.rotary_width >= 2:
                    factor_keys.add((attn.rotary_width, attn.rope_theta))
                if attn.is_sparse and sparse.sparse_indexer_use_rope:
                    width = min(sparse.sparse_indexer_rope_dim, sparse.proxy_dim)
                    if width >= 2:
                        factor_keys.add((width, attn.rope_theta))
            attention_metadata = replace(
                attention_metadata,
                rope_factors={
                    (width, theta, device): step5_rope_factors(position_ids, width, theta, device)
                    for width, theta in sorted(factor_keys)
                },
            )
        collected = () if output_hidden_states else None
        for layer in self.layers:
            if output_hidden_states:
                collected += (hidden_states,)
            if self.gradient_checkpointing and self.training:
                # Return the auxiliary loss through checkpointing to retain its backward edge.
                hidden_states, layer.self_attn.aux_loss = self._gradient_checkpointing_func(
                    partial(_decoder_layer_with_aux_loss, layer),
                    hidden_states,
                    position_ids,
                    attention_mask,
                    attention_metadata,
                )
            else:
                hidden_states = layer(hidden_states, position_ids, attention_mask, attention_metadata)
        hidden_states = self.norm(hidden_states.to(self.embed_tokens.weight.dtype))
        if output_hidden_states:
            collected += (hidden_states,)
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=collected,
            attentions=None,
        )
        return output if return_dict else output.to_tuple()


class Step5ForConditionalGeneration(Step5PreTrainedModel):
    """Fuse Step5 image features with the text decoder for conditional generation."""

    config_class = Step5VLConfig
    _tied_weights_keys: list[str] = []

    def __init__(self, config: Step5VLConfig, *, fused_experts: bool = False) -> None:
        """Build native HF expert projections or fused parameters for converted training weights."""
        super().__init__(config)
        text = config.text_config
        self.model = _Step5Decoder(text, fused_experts=fused_experts)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.vision_model = Step5VisionEncoder(config.vision_config)
        self.vit_large_projector = nn.Linear(
            config.vision_config.width * 4,
            text.hidden_size,
            bias=config.projector_bias,
        )
        self.post_init()
        if fused_experts:
            _materialize_meta_buffers(self)
            self._step5_expert_layout_prepared = True

    def configure_context_parallel(
        self,
        *,
        cp_group: dist.ProcessGroup,
        ulysses_group: dist.ProcessGroup,
    ) -> None:
        """Bind Training's groups to the decoder before FSDP wrapping.

        Pure Ulysses requires identical rank order and evenly partitioned Q and KV heads.
        A singleton group leaves the decoder unsharded.
        """
        if cp_group is None or ulysses_group is None:
            raise ValueError("Step5 CP requires explicit CP and Ulysses groups")
        if dist.get_process_group_ranks(cp_group) != dist.get_process_group_ranks(ulysses_group):
            raise ValueError("Step5 CP requires pure Ulysses with matching CP and Ulysses ranks")
        if self.model.cp_group is not None:
            raise ValueError("Step5 context parallel groups are already bound")
        size = dist.get_world_size(cp_group)
        if size == 1:
            return
        text = self.config.text_config
        if text.num_attention_heads % size or text.num_attention_groups % size:
            raise ValueError("Step5 Ulysses size must divide Q and KV head counts")
        self.model.cp_group = cp_group
        self.model.ulysses_group = ulysses_group

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the text token embedding module."""
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        """Replace text token embeddings through the Transformers interface."""
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the language-model output head."""
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        """Replace the language-model output head."""
        self.lm_head = value

    def _encode_images(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim < 4:
            raise ValueError("pixel_values must have at least four dimensions")
        pixels = pixels.reshape(-1, *pixels.shape[-3:])
        weight = self.vision_model.conv1.weight
        pixels = pixels.to(device=weight.device, dtype=weight.dtype)
        features = self.vision_model(pixels)
        grid_h, grid_w = (side // self.vision_model.patch_size for side in pixels.shape[-2:])
        features = features.transpose(1, 2).reshape(pixels.shape[0], -1, grid_h, grid_w)
        features = self.vision_model.vit_downsampler1(features)
        features = self.vision_model.vit_downsampler2(features)
        return self.vit_large_projector(features.flatten(2).transpose(1, 2))

    @staticmethod
    def _zero_vision_dependency(features: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(features.reshape(-1)[0]) * 0

    def _empty_vision_batch(self, side: int) -> torch.Tensor:
        weight = self.vision_model.conv1.weight
        return torch.zeros(
            (1, self.config.vision_config.num_channels, side, side), dtype=weight.dtype, device=weight.device
        )

    def _aligned_crop_batch(self, pixels: torch.Tensor | None, overview: torch.Tensor) -> torch.Tensor:
        if pixels is None:
            # One output cell after the two stride-2 downsamplers.
            crop_side = 4 * self.vision_model.patch_size
            pixels = self._empty_vision_batch(crop_side)
        # Keep crop backward ahead of overview backward on every FSDP rank.
        return self._encode_images(pixels + self._zero_vision_dependency(overview).to(pixels))

    def get_multimodal_embeddings(
        self,
        pixel_values: torch.Tensor | None = None,
        patch_pixel_values: torch.Tensor | None = None,
        num_patches: torch.Tensor | list[int] | None = None,
        image_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Encode and concatenate crop/overview features in placeholder order."""
        if image_embeds is not None:
            if any(value is not None for value in (pixel_values, patch_pixel_values, num_patches)):
                raise ValueError("image_embeds and pixel inputs are mutually exclusive")
            if image_embeds.ndim < 2 or image_embeds.shape[-1] != self.config.text_config.hidden_size:
                raise ValueError("image_embeds must end in text hidden_size")
            return image_embeds.reshape(-1, image_embeds.shape[-1])
        if pixel_values is None:
            if patch_pixel_values is not None or num_patches is not None:
                raise ValueError("Crop inputs require overview pixel_values")
            return None
        if pixel_values.ndim < 4:
            raise ValueError("pixel_values must have at least four dimensions")
        pixels = pixel_values.reshape(-1, *pixel_values.shape[-3:])
        counts = (
            [0] * pixels.shape[0]
            if num_patches is None
            else list(num_patches.tolist() if isinstance(num_patches, torch.Tensor) else num_patches)
        )
        if len(counts) != pixels.shape[0] or any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0 for count in counts
        ):
            raise ValueError("num_patches must contain one nonnegative integer per overview image")
        overview = self._encode_images(pixels)
        patches = None
        patch_pixels = None
        if patch_pixel_values is not None:
            if patch_pixel_values.ndim < 4:
                raise ValueError("patch_pixel_values must have at least four dimensions")
            candidate = patch_pixel_values.reshape(-1, *patch_pixel_values.shape[-3:])
            if candidate.shape[0]:
                patch_pixels = candidate
        if self.config.enable_vision_collective_alignment and self.training:
            aligned_patches = self._aligned_crop_batch(patch_pixels, overview)
            if patch_pixels is None:
                overview = overview + self._zero_vision_dependency(aligned_patches)
            else:
                patches = aligned_patches
        elif patch_pixels is not None:
            patches = self._encode_images(patch_pixels)
        if sum(counts) != (0 if patches is None else patches.shape[0]):
            raise ValueError("num_patches does not match the overview and crop batches")
        merged = []
        offset = 0
        for index, count in enumerate(counts):
            if count:
                merged.append(patches[offset : offset + count].flatten(0, 1))
            merged.append(overview[index])
            offset += count
        return torch.cat(merged, dim=0)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        patch_pixel_values: torch.Tensor | None = None,
        num_patches: torch.Tensor | list[int] | None = None,
        image_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs: object,
    ) -> Step5CausalLMOutput | tuple:
        """Run the text decoder and optionally insert image features and compute loss.

        With CP, pass complete unshifted labels, zero-based continuous positions
        and a right-padded mask. Logits and hidden states cover the padded local
        shard, while LM and auxiliary losses are reduced over the entire group.
        """
        supplied_images = any(
            value is not None for value in (pixel_values, patch_pixel_values, num_patches, image_embeds)
        )
        if inputs_embeds is not None and supplied_images:
            raise ValueError("inputs_embeds and image inputs are mutually exclusive")
        if supplied_images:
            if input_ids is None:
                raise ValueError("Image inputs require input_ids with image placeholders")
            features = self.get_multimodal_embeddings(pixel_values, patch_pixel_values, num_patches, image_embeds)
            mask = input_ids == self.config.image_token_id
            if features.shape[0] != int(mask.sum().item()):
                raise ValueError("Image feature count does not match image placeholders")
            inputs_embeds = self.model.embed_tokens(input_ids.masked_fill(mask, 0))
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[mask] = features.to(inputs_embeds)
            input_ids = None
        elif input_ids is not None and torch.any(input_ids == self.config.image_token_id):
            raise ValueError("Image placeholders require image inputs")
        if self.config.enable_vision_collective_alignment and self.training and pixel_values is None:
            dummy_overview = self._encode_images(self._empty_vision_batch(self.config.vision_config.image_size))
            dummy_crops = self._aligned_crop_batch(None, dummy_overview)
            if inputs_embeds is None:
                inputs_embeds = self.model.embed_tokens(input_ids)
                input_ids = None
            inputs_embeds = inputs_embeds + self._zero_vision_dependency(dummy_crops).to(inputs_embeds)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        cp_group = self.model.cp_group
        loss = None
        if labels is not None:
            if cp_group is not None:
                loss = cp_compute_lm_loss(logits, labels, cp_group)
            else:
                loss = ForCausalLMLoss(logits, labels, logits.shape[-1])
        auxiliary_losses = [
            layer.self_attn.aux_loss for layer in self.model.layers if layer.self_attn.aux_loss is not None
        ]
        aux_loss = torch.stack(auxiliary_losses).mean() if auxiliary_losses else None
        if cp_group is not None and aux_loss is not None:
            # All ranks own equally many groups. Reduce once outside layer recomputation.
            aux_loss = cp_all_reduce_forward_backward(aux_loss / dist.get_world_size(cp_group), cp_group)
        if loss is not None and aux_loss is not None:
            loss = loss + self.config.text_config.sparse_indexer_loss_weight * aux_loss
        result = Step5CausalLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            aux_loss=aux_loss,
        )
        return result if return_dict else result.to_tuple()


def register_step5() -> None:
    """Register the local multimodal model for Transformers AutoModel loading."""
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register(Step5VLConfig.model_type, Step5VLConfig, exist_ok=True)
    AutoModelForCausalLM.register(Step5VLConfig, Step5ForConditionalGeneration, exist_ok=True)
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        # Older Transformers versions provide only the causal LM entry point.
        return
    AutoModelForImageTextToText.register(Step5VLConfig, Step5ForConditionalGeneration, exist_ok=True)
