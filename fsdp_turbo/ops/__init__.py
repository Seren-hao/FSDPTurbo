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

from fsdp_turbo.ops.registry import (
    _OPERATOR_REGISTRY,
    dispatch_op,
    get_op,
    register_op,
    set_ops_backend_config,
)
import fsdp_turbo.ops.cpu
from fsdp_turbo.ops.flash_attention import transformers_flash_attention
from fsdp_turbo.ops import (
    absorbed_sparse_flash_attention,
    bf16_fp32_linear,
    causal_lightning_indexer,
    dual_bank_sparse_flash_mla,
    dual_swiglu,
    flash_attention,
    indexer_kl_loss,
    leading_partial_rope,
    partial_rope_hadamard,
    split_partial_rope,
    block_sparse_attention,
    csa_compress_regions,
    region_attention_logsumexp,
    select_indexer_regions,
    rms_norm_gated,
    text_gated_residual,
    qsa_id2mask,
    clipped_swiglu,
    cce_loss,
    mega_moe,
    rms_norm,
    compressor,
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
    lightning_indexer_v2,
    quant_lightning_indexer_v2,
    sparse_lightning_indexer,
    quant_sparse_lightning_indexer,
    einsum,
    engram_gate,
    fused_matmul,
    all2all_grouped_matmul,
    grouped_matmul,
    grouped_matmul_all2all,
    hf32_linear,
    ihc_post,
    ihc_pre,
    kda,
    kda_p2p,
    lightning_indexer,
    mhc,
    moe_gating_topk,
    mx_to_block_mx_quant,
    sqrtsoftplus_router,
    rope,
    sigmoid_gate,
    sparse_flash_attention,
    sparse_flash_mla,
    sparse_lightning_indexer_kl_loss_grad,
    transpose_batch_matmul,
    nz_linear,
    add_rms_norm,
    add_rms_norm_backward,
    moe_topk_softmax,
)
from fsdp_turbo.utils.device import get_accelerator_name

try:
    accelerator_name = get_accelerator_name()
except RuntimeError:
    # CPU-only environments keep the legacy "try both optional backends"
    # behaviour so CPU unit tests do not depend on a device.
    accelerator_name = None

if accelerator_name in (None, 'npu'):
    try:
        import fsdp_turbo.ops.npu  # noqa: F401
    except ImportError:
        pass
if accelerator_name in (None, 'cuda'):
    try:
        import fsdp_turbo.ops.cuda  # noqa: F401
    except ImportError:
        pass

__all__ = [
    'register_op',
    'get_op',
    'dispatch_op',
    'set_ops_backend_config',
    '_OPERATOR_REGISTRY',
    'rms_norm_gated',
    'absorbed_sparse_flash_attention',
    'bf16_fp32_linear',
    'causal_lightning_indexer',
    'dual_bank_sparse_flash_mla',
    'dual_swiglu',
    'indexer_kl_loss',
    'leading_partial_rope',
    'partial_rope_hadamard',
    'split_partial_rope',
    'text_gated_residual',
    'qsa_id2mask',
    'flash_attention',
    'transformers_flash_attention',
    'block_sparse_attention',
    'csa_compress_regions',
    'region_attention_logsumexp',
    'select_indexer_regions',
    'clipped_swiglu',
    'cce_loss',
    'mega_moe',
    'rms_norm',
    'compressor',
    'chunk_gated_delta_rule',
    'fused_recurrent_gated_delta_rule',
    'lightning_indexer_v2',
    'ihc_post',
    'ihc_pre',
    'kda',
    'kda_p2p',
    'quant_lightning_indexer_v2',
    'sparse_lightning_indexer',
    'quant_sparse_lightning_indexer',
    'lightning_indexer',
    'sigmoid_gate',
    'sparse_flash_attention',
    'sparse_flash_mla',
    'sparse_lightning_indexer_kl_loss_grad',
    'mhc',
    'moe_gating_topk',
    'mx_to_block_mx_quant',
    'sqrtsoftplus_router',
    'einsum',
    'engram_gate',
    'fused_matmul',
    'all2all_grouped_matmul',
    'grouped_matmul',
    'grouped_matmul_all2all',
    'hf32_linear',
    'rope',
    'transpose_batch_matmul',
    'nz_linear',
    'add_rms_norm',
    'add_rms_norm_backward',
    'moe_topk_softmax',
]
