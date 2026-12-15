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

"""Step5 pretrained loading, initialization and mixed-precision preparation."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING
import torch
from torch import nn
from transformers.modeling_utils import PreTrainedModel
from .configuration import Step5Config, Step5VLConfig
from .experts import Step5MoE, _StackedExpertProjection
from .normalization import Step5RMSNorm, Step5FP32Linear, Step5FP32LayerNorm

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig


def convert_step5_model_dtype(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    """Cast matmuls while retaining Step-5's FP32 norm/indexer contract.

    Training either synchronizes decoder FP32 replicas or isolates these
    modules through ``configure_step5_fsdp_plan``.
    """
    for module in model.modules():
        module_dtype = (
            torch.float32 if isinstance(module, (Step5RMSNorm, Step5FP32LayerNorm, Step5FP32Linear)) else dtype
        )
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.to(module_dtype)
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point():
                buffer_dtype = torch.float32 if buffer_name in ("ssmax_s", "router_bias") else module_dtype
                buffer.data = buffer.data.to(buffer_dtype)
    return model


@torch.no_grad()
def initialize_step5_model(model: nn.Module) -> nn.Module:
    """Initialize a Step-5 model after ``meta`` construction and sharding.

    ``to_empty`` only allocates storage; it does not preserve constructor-time
    values.  Besides ordinary Linear/Conv/Embedding modules, Step-5 owns raw
    expert tensors, zero-centered RMSNorm weights, persistent FP32 buffers and
    several vision parameters.  Initialize all of them on their already
    sharded local storage so full-depth random initialization never needs a
    complete per-rank model allocation.
    """
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("Step-5 parameters must be materialized before initialization")

    pretrained_model = next(
        (module for module in model.modules() if isinstance(module, Step5PreTrainedModel)),
        None,
    )
    if pretrained_model is None:
        raise TypeError("initialize_step5_model requires a Step5PreTrainedModel")
    init_weights = pretrained_model._init_weights

    def initialize_module(module: nn.Module) -> None:
        init_weights(module)
        if isinstance(module, Step5RMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, nn.LayerNorm):
            module.reset_parameters()

        reset = getattr(module, "reset_step5_parameters", None)
        if callable(reset):
            reset()

    model.apply(initialize_module)
    for name, buffer in model.named_buffers():
        if name.endswith(("ssmax_s", "router_bias")):
            nn.init.zeros_(buffer)
    return model


def configure_step5_fsdp_plan(fsdp_plan: FSDPPlanConfig) -> None:
    """Split Step-5 FP32 parameters from each BF16 decoder-layer group."""
    from torch.distributed.fsdp import MixedPrecisionPolicy

    fp32_policy = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        output_dtype=None,
        cast_forward_inputs=False,
    )
    fp32_module_patterns = (
        "model.layers.{*}.self_attn.q_norm",
        "model.layers.{*}.self_attn.k_norm",
        "model.layers.{*}.self_attn.sparse_indexer_q_norm",
        "model.layers.{*}.self_attn.sparse_indexer_k_norm",
        "model.layers.{*}.self_attn.sparse_indexer_w",
        "model.layers.{*}.input_layernorm",
        "model.layers.{*}.post_attention_layernorm",
        "model.norm",
    )
    for pattern in fp32_module_patterns:
        plan = fsdp_plan.apply_modules.setdefault(pattern, {})
        plan.setdefault("mp_policy", fp32_policy)


class Step5PreTrainedModel(PreTrainedModel):
    """Provide Transformers loading and initialization for the local Step5 structure."""

    config_class = Step5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Step5DecoderLayer", "EncoderVisionBlock"]
    _supports_sdpa = True
    _step5_expert_layout_prepared = False
    _keep_in_fp32_modules = [
        "q_norm",
        "k_norm",
        "sparse_indexer_q_norm",
        "sparse_indexer_k_norm",
        "sparse_indexer_w",
        "input_layernorm",
        "post_attention_layernorm",
        "norm",
        "router_bias",
        "ssmax_s",
    ]

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str] | None,
        *model_args: object,
        **kwargs: object,
    ) -> Step5PreTrainedModel:
        """Load released BF16 weights with stacked expert projections."""
        config = kwargs.pop("config", None)
        if config is None or isinstance(config, (str, PathLike)):
            config_kwargs = {key: value for key, value in kwargs.items() if key != "return_unused_kwargs"}
            config, unused = cls.config_class.from_pretrained(
                config or pretrained_model_name_or_path,
                return_unused_kwargs=True,
                **config_kwargs,
            )
            # Keep options consumed by config loading that the weight loader also needs.
            shared_options = (
                "cache_dir",
                "force_download",
                "local_files_only",
                "token",
                "revision",
                "subfolder",
                "proxies",
                "_commit_hash",
                "_from_auto",
                "_from_pipeline",
                "dtype",
                "torch_dtype",
                "attn_implementation",
                "experts_implementation",
            )
            kwargs = {key: kwargs[key] for key in shared_options if key in kwargs} | unused
        if not isinstance(config, Step5VLConfig):
            raise ValueError("Step5 checkpoint loading requires the multimodal Step5VLConfig")
        if config.text_config._quantization_config:
            raise ValueError("Use a BF16 checkpoint or meta random initialization for Step5 training")
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, config=config, **kwargs)

    def _init_weights(self, module: nn.Module) -> None:
        config = getattr(self.config, "text_config", self.config)
        initializer_range = getattr(config, "initializer_range", 0.02)
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        elif isinstance(module, _StackedExpertProjection):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        elif isinstance(module, Step5MoE) and hasattr(module, "experts"):
            nn.init.normal_(module.experts.gate_up_proj, mean=0.0, std=initializer_range)
            nn.init.normal_(module.experts.down_proj, mean=0.0, std=initializer_range)

    def init_weights(self) -> None:
        """Initialize standard HF weights or the converted expert shards."""
        if self._step5_expert_layout_prepared:
            initialize_step5_model(self)
        else:
            super().init_weights()
