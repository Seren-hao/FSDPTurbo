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

"""Backend selection for transpose_batch_matmul."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import transpose_batch_matmul_eager  # noqa: F401

try:
    from . import transpose_batch_matmul_ascendc  # noqa: F401
except ImportError:
    pass


def transpose_batch_matmul(x: torch.Tensor, weight: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Multiply [T, N, I] by [N, I, O] or transposed [N, O, I] weights, returning [T, N, O]."""
    return dispatch_op("transpose_batch_matmul", x, weight, transpose)
