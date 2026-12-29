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

"""Operator backend configuration schemas."""

from dataclasses import dataclass, field

from fsdp_turbo.ops.registry import Backend


@dataclass
class OpsPolicyConfig:
    """Allow explicitly configured operators to fall back by name."""

    enable_fallback: list[str] = field(default_factory=list)


@dataclass
class OpsConfig:
    """Per-operator backend selections and fallback policy."""

    absorbed_sparse_flash_attention: Backend | None = None
    add_rms_norm: Backend | None = None
    add_rms_norm_backward: Backend | None = None
    all2all_grouped_matmul: Backend | None = None
    bf16_fp32_linear: Backend | None = None
    block_sparse_attention: Backend | None = None
    block_sparse_attention_tnd: Backend | None = None
    causal_flash_attention: Backend | None = None
    causal_lightning_indexer: Backend | None = None
    chunk_gated_delta_rule: Backend | None = None
    clipped_swiglu: Backend | None = None
    compressor: Backend | None = None
    csa_compress_regions: Backend | None = None
    dual_bank_sparse_flash_mla: Backend | None = None
    dual_swiglu: Backend | None = None
    einsum: Backend | None = None
    engram_gate: Backend | None = None
    flash_attention: Backend | None = None
    transformers_flash_attention: Backend | None = None
    grouped_matmul: Backend | None = None
    grouped_matmul_all2all: Backend | None = None
    hf32_linear: Backend | None = None
    ihc_post: Backend | None = None
    ihc_pre: Backend | None = None
    indexer_kl_loss: Backend | None = None
    inplace_rope: Backend | None = None
    leading_partial_rope: Backend | None = None
    lightning_indexer: Backend | None = None
    lightning_indexer_kl_loss: Backend | None = None
    lightning_indexer_v2: Backend | None = None
    mega_moe: Backend | None = None
    mhc_post: Backend | None = None
    mhc_pre_sinkhorn: Backend | None = None
    mhc_pre_sinkhorn_premix: Backend | None = None
    moe_gating_topk: Backend | None = None
    moe_topk_softmax: Backend | None = None
    mx_to_block_mx_quant: Backend | None = None
    nz_linear: Backend | None = None
    partial_rope: Backend | None = None
    partial_rope_hadamard: Backend | None = None
    qsa_id2mask: Backend | None = None
    quant_lightning_indexer_v2: Backend | None = None
    quant_sparse_lightning_indexer: Backend | None = None
    region_attention_logsumexp: Backend | None = None
    rms_norm: Backend | None = None
    rope: Backend | None = None
    rotary_mul: Backend | None = None
    select_indexer_regions: Backend | None = None
    sigmoid_gate: Backend | None = None
    sparse_flash_attention: Backend | None = None
    sparse_flash_mla: Backend | None = None
    sparse_lightning_indexer: Backend | None = None
    sparse_lightning_indexer_kl_loss_grad: Backend | None = None
    split_partial_rope: Backend | None = None
    sqrtsoftplus_router: Backend | None = None
    text_gated_residual: Backend | None = None
    transpose_batch_matmul: Backend | None = None
    config: OpsPolicyConfig = field(default_factory=OpsPolicyConfig)
