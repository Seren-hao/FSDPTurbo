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

"""Ascend NPU implementation for causal_lightning_indexer."""

import torch
import torch_npu

from fsdp_turbo.ops._sparse_utils import as_npu_nd
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.jit_cache import ensure_catlass_cache_dir


@register_op("causal_lightning_indexer", "ascendc", devices=("npu",))
def causal_lightning_indexer_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    actual_seq_lengths_query: torch.Tensor | None = None,
    actual_seq_lengths_key: torch.Tensor | None = None,
    use_flashinfer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select causal top-k indices using TorchNPU or flashinfer.glm_v5 on Ascend NPU."""
    if actual_seq_lengths_query is not None and actual_seq_lengths_key is not None:
        indices, scores = torch_npu.npu_lightning_indexer(
            query.contiguous().to(torch.bfloat16),
            key.contiguous().to(torch.bfloat16),
            weights.contiguous().to(torch.bfloat16),
            actual_seq_lengths_query=actual_seq_lengths_query.to(device=query.device, dtype=torch.int32).contiguous(),
            actual_seq_lengths_key=actual_seq_lengths_key.to(device=query.device, dtype=torch.int32).contiguous(),
            layout_query="TND",
            layout_key="TND",
            sparse_count=topk,
            sparse_mode=3,
            return_value=True,
        )
        return indices.squeeze(1).to(torch.int32), scores.squeeze(1)

    if use_flashinfer:
        try:
            import flashinfer
        except ImportError:
            flashinfer = None
        if flashinfer is not None:
            ensure_catlass_cache_dir()
            query_bf16 = as_npu_nd(query.to(torch.bfloat16), torch_npu)
            key_bf16 = as_npu_nd(key.to(torch.bfloat16), torch_npu)
            weights_bf16 = as_npu_nd(weights.to(torch.bfloat16), torch_npu)
            indices, _ = flashinfer.glm_v5.lightning_indexer(
                query_bf16,
                key_bf16,
                weights_bf16,
                actual_seq_lengths_query=None,
                actual_seq_lengths_key=None,
                layout="BSND",
                topk_length=topk,
                sparse_mode=1,
                return_value=False,
            )
            return indices.squeeze(2).to(torch.int32), None

    indices, scores = torch_npu.npu_lightning_indexer(
        query.contiguous().to(torch.bfloat16),
        key.contiguous().to(torch.bfloat16),
        weights.contiguous().to(torch.bfloat16),
        actual_seq_lengths_query=None,
        actual_seq_lengths_key=None,
        layout_query="BSND",
        layout_key="BSND",
        sparse_count=topk,
        sparse_mode=3,
        return_value=True,
    )
    return indices.squeeze(2).to(torch.int32), scores.squeeze(2)
