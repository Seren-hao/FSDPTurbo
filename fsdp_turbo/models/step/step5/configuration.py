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

"""Configuration objects for the repository-local Step-5 implementation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy

from transformers.configuration_utils import PretrainedConfig
from fsdp_turbo.ops.config import OpsConfig
from fsdp_turbo.ops.registry import BACKEND_PRIORITY, Backend


_RETIRED_TRAINING_OPTIONS = {
    "enable_csa_compress_regions": "ops_csa_compress_regions",
    "use_fused_attention_mask": "ops_flash_attention",
    "use_fused_attention": "ops_flash_attention",
    "use_rotary_mul": "ops_rotary_mul",
    "use_rms_norm": "ops_rms_norm",
    "use_gbsa_sparse_tail": "ops_block_sparse_attention_tnd",
    "use_gbsa_long_tail": "ops_block_sparse_attention_tnd",
    "use_indexer_region_score": "ops_select_indexer_regions",
    "use_fused_routing_combine": None,
    "ops_moe_routing_combine": None,
    "dsa_indexed_fa_max_seq_len": "indexed_sparse_attention_mask_max_seq_len",
    "enable_region_topk_ids": None,
    "use_fused_clipped_swiglu": None,
    "expert_num_to_forward_prefetch": "parallel.fsdp_plan.num_to_forward_prefetch",
    "expert_num_to_backward_prefetch": "parallel.fsdp_plan.num_to_backward_prefetch",
    "bind_cpu_aff_clip": "the CPU_AFFINITY_CONF environment variable",
    "bind_cpu_affinity": "the CPU_AFFINITY_CONF environment variable",
    "use_dtype_bucketed_grad_clip": None,
}

_DSA_SWITCHES = (
    "use_dsa_all_select_fast_path",
    "use_dsa_vectorized_aux_loss",
    "use_dsa_hybrid_prefix_fast_path",
)
_DSA_LENGTHS = (
    "indexed_sparse_attention_mask_max_seq_len",
    "gbsa_query_chunk_size",
    "dsa_aux_query_chunk_size",
)
_VISION_ALIGNMENT = "enable_vision_collective_alignment"


def _require_bool_option(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def reject_retired_step5_options(names: Iterable[str], *, section: str) -> None:
    """Reject retired training keys in a Step5 configuration section."""
    for name in names:
        if name in _RETIRED_TRAINING_OPTIONS:
            replacement = _RETIRED_TRAINING_OPTIONS[name]
            if section in ("config", "text_config") and replacement and replacement.startswith("ops_"):
                replacement = f"text_config.ops.{replacement.removeprefix('ops_')}"
            guidance = f"Use {replacement}." if replacement is not None else "Remove this option."
            raise ValueError(f"{section}.{name} has been removed. {guidance}")
        if name.startswith("step5_"):
            raise ValueError(f"{section}.{name} has been removed. Use the current Step5 feature names.")


class Step5SparseConfig:
    """Configuration of Step-5's DSA region indexer."""

    def __init__(
        self,
        enabled: bool = True,
        proxy_dim: int = 256,
        sparse_indexer_rope_dim: int = 32,
        sparse_indexer_use_rope: bool = True,
        sparse_indexer_num_heads: int = 16,
        sparse_indexer_num_k_heads: int = 1,
        sparse_indexer_q_norm_type: str = "rmsnorm",
        sparse_indexer_k_norm_type: str = "layernorm",
        sparse_indexer_csa_z_norm_type: str = "none",
        sparse_indexer_softmax_variant: str = "ssmax",
        sparse_indexer_ssmax_s_granularity: str = "q_head",
        num_provider_groups: int = 4,
        topk: int = 512,
        region_block_size: int = 8,
        compression_method: str = "csa_block_compress",
        attention_impl: str = "sparse_gqa",
        apply_to_layer_types: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        self.enabled = enabled
        self.proxy_dim = proxy_dim
        self.sparse_indexer_rope_dim = sparse_indexer_rope_dim
        self.sparse_indexer_use_rope = sparse_indexer_use_rope
        self.sparse_indexer_num_heads = sparse_indexer_num_heads
        self.sparse_indexer_num_k_heads = sparse_indexer_num_k_heads
        self.sparse_indexer_q_norm_type = sparse_indexer_q_norm_type
        self.sparse_indexer_k_norm_type = sparse_indexer_k_norm_type
        self.sparse_indexer_csa_z_norm_type = sparse_indexer_csa_z_norm_type
        self.sparse_indexer_softmax_variant = sparse_indexer_softmax_variant
        self.sparse_indexer_ssmax_s_granularity = sparse_indexer_ssmax_s_granularity
        self.num_provider_groups = num_provider_groups
        self.topk = topk
        self.region_block_size = region_block_size
        self.compression_method = compression_method
        self.attention_impl = attention_impl
        self.apply_to_layer_types = apply_to_layer_types or ["full_attention"]
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


class Step5VisionConfig(PretrainedConfig):
    """Configuration of the Step-5 perception encoder."""

    model_type = "perception_encoder"

    def __init__(
        self,
        width: int = 1536,
        layers: int = 47,
        heads: int = 16,
        num_channels: int = 3,
        image_size: int = 728,
        mlp_ratio: float = 8960 / 1536,
        patch_size: int = 14,
        hidden_act: str = "quick_gelu",
        layer_norm_eps: float = 1e-5,
        use_cls_token: bool = False,
        use_ln_pre: bool = True,
        use_ln_post: bool = False,
        use_abs_posemb: bool = True,
        use_rope2d: bool = True,
        ls_init_value: float | None = 0.1,
        **kwargs: object,
    ) -> None:
        self.width = width
        self.layers = layers
        self.heads = heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.use_cls_token = use_cls_token
        self.use_ln_pre = use_ln_pre
        self.use_ln_post = use_ln_post
        self.use_abs_posemb = use_abs_posemb
        self.use_rope2d = use_rope2d
        self.ls_init_value = ls_init_value
        super().__init__(**kwargs)


class Step5Config(PretrainedConfig):
    """Configuration of the Step-5 decoder and its trailing MTP metadata.

    A positive ``indexed_sparse_attention_mask_max_seq_len`` enables mask FA
    for supported sparse tails up to that valid sequence length. It requires
    fused mask attention and GBSA sparse-tail mode. ``ops[\"select_indexer_regions\"]``
    selects between AscendC and PyTorch scoring and TopK.
    """

    model_type = "step5"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 13824,
        num_hidden_layers: int = 92,
        vocab_size: int = 128896,
        num_attention_heads: int = 64,
        num_attention_groups: int = 4,
        head_dim: int = 192,
        rms_norm_eps: float = 1e-5,
        norm_dtype: str = "float32",
        fp32_residual_connection: bool = True,
        use_head_wise_attn_gate: bool = True,
        rope_theta: float | list[float] = 10000.0,
        partial_rotary_factors: list[float] | None = None,
        layer_types: list[str] | None = None,
        sliding_window: int | None = 512,
        rope_scaling: dict[str, object] | None = None,
        yarn_only_types: list[str] | None = None,
        max_position_embeddings: int = 1048576,
        use_moe: bool = True,
        moe_intermediate_size: int = 1536,
        share_expert_dim: int = 1536,
        moe_num_experts: int = 352,
        moe_top_k: int = 8,
        moe_layer_list: list[int] | None = None,
        use_moe_router_bias: bool = True,
        need_fp32_gate: bool = True,
        norm_expert_weight: bool = True,
        moe_router_scaling_factor: float = 3.0,
        swiglu_limits: list[float] | None = None,
        swiglu_limits_shared: list[float] | None = None,
        num_nextn_predict_layers: int = 3,
        sparse_config: dict[str, object] | Step5SparseConfig | None = None,
        sparse_indexer_loss_weight: float = 0.01,
        enable_dsa_aux_loss: bool = False,
        ops: dict[str, Backend | None] | None = None,
        use_dsa_all_select_fast_path: bool = False,
        use_dsa_vectorized_aux_loss: bool = False,
        use_dsa_hybrid_prefix_fast_path: bool = False,
        gbsa_query_chunk_size: int = 0,
        dsa_aux_query_chunk_size: int = 64,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int | list[int] | None = None,
        initializer_range: float = 0.02,
        rope_parameters: dict[str, object] | None = None,
        indexed_sparse_attention_mask_max_seq_len: int = 0,
        **kwargs: object,
    ) -> None:
        reject_retired_step5_options(kwargs, section="text_config")
        for name in kwargs:
            if name.startswith("ops_"):
                raise ValueError(
                    f"text_config.{name} has been removed. Use text_config.ops.{name.removeprefix('ops_')}."
                )
        total_layers = num_hidden_layers + num_nextn_predict_layers
        serialized_types = list(layer_types or ["full_attention"] * total_layers)
        if len(serialized_types) != total_layers:
            raise ValueError(
                "layer_types must contain one entry per decoder and MTP layer: "
                f"expected {total_layers}, got {len(serialized_types)}"
            )
        rope_theta = list(rope_theta) if isinstance(rope_theta, (list, tuple)) else [rope_theta] * total_layers
        partial_rotary_factors = list(partial_rotary_factors or [1.0] * total_layers)
        if len(rope_theta) != total_layers or len(partial_rotary_factors) != total_layers:
            raise ValueError("rope_theta and partial_rotary_factors must cover decoder and MTP layers")
        if hidden_size <= 0 or head_dim <= 0:
            raise ValueError("hidden_size and head_dim must be positive")
        if num_attention_heads % num_attention_groups:
            raise ValueError("num_attention_heads must be divisible by num_attention_groups")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.num_attention_heads = num_attention_heads
        self.num_attention_groups = num_attention_groups
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.norm_dtype = norm_dtype
        self.fp32_residual_connection = fp32_residual_connection
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        self.rope_theta = rope_theta
        self.partial_rotary_factors = partial_rotary_factors
        self.layer_types = serialized_types[:num_hidden_layers]
        self._mtp_layer_types = serialized_types[num_hidden_layers:]
        self.sliding_window = sliding_window
        self.max_position_embeddings = max_position_embeddings
        self.rope_parameters = rope_parameters if rope_parameters is not None else rope_scaling
        self.yarn_only_types = yarn_only_types or []
        self.use_moe = use_moe
        self.moe_intermediate_size = moe_intermediate_size
        self.share_expert_dim = share_expert_dim
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.moe_layer_list = list(moe_layer_list or [])
        self.use_moe_router_bias = use_moe_router_bias
        self.need_fp32_gate = need_fp32_gate
        self.norm_expert_weight = norm_expert_weight
        self.moe_router_scaling_factor = moe_router_scaling_factor
        self.swiglu_limits = list(swiglu_limits or [])
        self.swiglu_limits_shared = list(swiglu_limits_shared or [])
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.initializer_range = initializer_range
        self.sparse_indexer_loss_weight = sparse_indexer_loss_weight
        self.enable_dsa_aux_loss = bool(enable_dsa_aux_loss)
        self.ops = {} if ops is None else ops
        self.use_dsa_all_select_fast_path = use_dsa_all_select_fast_path
        self.use_dsa_vectorized_aux_loss = use_dsa_vectorized_aux_loss
        self.use_dsa_hybrid_prefix_fast_path = use_dsa_hybrid_prefix_fast_path
        self.gbsa_query_chunk_size = gbsa_query_chunk_size
        self.dsa_aux_query_chunk_size = dsa_aux_query_chunk_size
        self.indexed_sparse_attention_mask_max_seq_len = indexed_sparse_attention_mask_max_seq_len
        self.validate_training_kernels()
        self.ops = self.ops.copy()
        self.sparse_config = (
            sparse_config
            if isinstance(sparse_config, Step5SparseConfig)
            else Step5SparseConfig(**sparse_config)
            if sparse_config
            else None
        )
        if self.sparse_config is not None:
            if self.sparse_config.num_provider_groups != num_attention_groups:
                raise ValueError("DSA provider groups must match attention KV groups")
            if self.sparse_config.sparse_indexer_num_heads % num_attention_groups:
                raise ValueError("DSA indexer heads must be divisible by provider groups")
        kwargs.pop("num_experts_per_tok", None)
        # Preserve quantization metadata without attaching a Transformers quantizer.
        self._quantization_config = kwargs.pop("quantization_config", None)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id if eos_token_id is not None else [1, 2],
            **kwargs,
        )

    def validate_training_kernels(self) -> None:
        """Validate selected backends and their attention-path prerequisites."""
        if not isinstance(self.ops, dict):
            raise ValueError("ops must be a YAML mapping")
        try:
            OpsConfig(**self.ops)
        except TypeError as error:
            raise ValueError(f"Invalid Step5 ops configuration: {error}") from error
        for name, backend in self.ops.items():
            if name != "config" and backend is not None and backend not in BACKEND_PRIORITY:
                raise ValueError(f"ops.{name} must be one of {BACKEND_PRIORITY} or null")
        for name in _DSA_SWITCHES:
            _require_bool_option(name, getattr(self, name))
        for name in _DSA_LENGTHS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        gbsa = self.ops.get("block_sparse_attention_tnd") == "ascendc"
        if self.indexed_sparse_attention_mask_max_seq_len and not (
            gbsa and self.ops.get("flash_attention") == "ascendc"
        ):
            raise ValueError(
                "indexed_sparse_attention_mask_max_seq_len requires "
                "accelerated flash_attention and block_sparse_attention_tnd in ops"
            )
        if self.use_dsa_vectorized_aux_loss and not self.use_dsa_all_select_fast_path:
            raise ValueError("use_dsa_vectorized_aux_loss requires use_dsa_all_select_fast_path")
        if self.use_dsa_hybrid_prefix_fast_path and not self.use_dsa_vectorized_aux_loss:
            raise ValueError("use_dsa_hybrid_prefix_fast_path requires use_dsa_vectorized_aux_loss")
        if gbsa and not self.use_dsa_hybrid_prefix_fast_path:
            raise ValueError("GBSA sparse-tail options require use_dsa_hybrid_prefix_fast_path")
        if self.ops.get("select_indexer_regions") == "ascendc" and not gbsa:
            raise ValueError("Accelerated select_indexer_regions in ops requires the GBSA sparse-tail path")

    @property
    def num_key_value_heads(self) -> int:
        """Return the KV head count under the Transformers config name."""
        return self.num_attention_groups

    @property
    def num_experts_per_tok(self) -> int:
        """Return the number of routed experts per token."""
        return self.moe_top_k

    def layer_type(self, layer_idx: int) -> str:
        """Return the configured attention type for a decoder or MTP layer."""
        if layer_idx < self.num_hidden_layers:
            return self.layer_types[layer_idx]
        mtp_idx = layer_idx - self.num_hidden_layers
        if mtp_idx < 0 or mtp_idx >= len(self._mtp_layer_types):
            raise IndexError(f"layer index {layer_idx} is outside the configured layers")
        return self._mtp_layer_types[mtp_idx]

    def is_sparse_layer(self, layer_idx: int) -> bool:
        """Report whether sparse attention applies to this layer type."""
        sparse = self.sparse_config
        return bool(sparse and sparse.enabled and self.layer_type(layer_idx) in sparse.apply_to_layer_types)

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Report whether the layer uses routed experts."""
        return self.use_moe and layer_idx in self.moe_layer_list

    def sliding_window_for(self, layer_idx: int) -> int | None:
        """Return the window size for a sliding-attention layer."""
        return self.sliding_window if self.layer_type(layer_idx) == "sliding_attention" else None

    def to_dict(self) -> dict[str, object]:
        """Serialize text settings, including MTP and quantization metadata."""
        output = super().to_dict()
        output["layer_types"] = list(self.layer_types) + list(output.pop("_mtp_layer_types", []))
        sparse = output.get("sparse_config")
        if isinstance(sparse, Step5SparseConfig):
            output["sparse_config"] = sparse.to_dict()
        output.pop("_quantization_config", None)
        if self._quantization_config is not None:
            output["quantization_config"] = self._quantization_config
        return output


class Step5VLConfig(PretrainedConfig):
    """Multimodal Step-5 config with optional training-time vision collective alignment."""

    model_type = "step5_vl"
    sub_configs = {"text_config": Step5Config, "vision_config": Step5VisionConfig}

    def __init__(
        self,
        text_config: dict[str, object] | Step5Config | None = None,
        vision_config: dict[str, object] | Step5VisionConfig | None = None,
        image_token_id: int = 128001,
        image_token_len: int = 169,
        patch_token_len: int = 81,
        projector_bias: bool = False,
        vision_select_layer: int = -1,
        enable_vision_collective_alignment: bool = False,
        **kwargs: object,
    ) -> None:
        reject_retired_step5_options(kwargs, section="config")
        if "ops" in kwargs:
            raise ValueError("Step5 HF configuration requires operator selections under text_config.ops")
        quantization = kwargs.pop("quantization_config", None)
        text = text_config.to_dict() if isinstance(text_config, Step5Config) else dict(text_config or {})
        if quantization is not None:
            text["quantization_config"] = quantization
        self.text_config = text_config if isinstance(text_config, Step5Config) else Step5Config(**text)
        self.vision_config = (
            vision_config
            if isinstance(vision_config, Step5VisionConfig)
            else Step5VisionConfig(**dict(vision_config or {}))
        )
        if vision_select_layer != -1:
            raise ValueError("Only vision_select_layer=-1 is supported")
        self.image_token_id = image_token_id
        self.image_token_len = image_token_len
        self.patch_token_len = patch_token_len
        self.projector_bias = projector_bias
        self.vision_select_layer = vision_select_layer
        self.enable_vision_collective_alignment = _require_bool_option(
            _VISION_ALIGNMENT, enable_vision_collective_alignment
        )
        kwargs.setdefault("bos_token_id", self.text_config.bos_token_id)
        kwargs.setdefault("eos_token_id", self.text_config.eos_token_id)
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

    def with_runtime_overrides(
        self,
        options: Mapping[str, object],
        op_backends: Mapping[str, Backend | None],
    ) -> Step5VLConfig:
        """Copy the config and validate explicit runtime overrides together with its HF settings.

        The caller may supply other model arguments in ``options``. Only Step5
        runtime options are read. An explicit null backend selects automatic dispatch.
        """
        config = deepcopy(self)
        text = config.text_config
        for name in (*_DSA_SWITCHES, *_DSA_LENGTHS):
            if name in options:
                setattr(text, name, options[name])
        if _VISION_ALIGNMENT in options:
            config.enable_vision_collective_alignment = _require_bool_option(
                _VISION_ALIGNMENT, options[_VISION_ALIGNMENT]
            )
        text.ops.update(op_backends)
        text.validate_training_kernels()
        return config

    def to_dict(self) -> dict[str, object]:
        """Serialize nested text and vision settings in HF layout."""
        output = super().to_dict()
        output["text_config"] = self.text_config.to_dict()
        quantization = output["text_config"].pop("quantization_config", None)
        if quantization is not None:
            output["quantization_config"] = quantization
        output["vision_config"] = self.vision_config.to_dict()
        return output


__all__ = ["Step5Config", "Step5SparseConfig", "Step5VisionConfig", "Step5VLConfig"]
