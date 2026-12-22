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

"""Portable transpose_batch_matmul reference."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("transpose_batch_matmul", "eager")
def transpose_batch_matmul_eager(x: torch.Tensor, weight: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Multiply [T, N, I] by [N, I, O] or transposed [N, O, I] weights, returning [T, N, O]."""
    return torch.einsum("tnd,nhd->tnh" if transpose else "tnh,nhd->tnd", x, weight)
