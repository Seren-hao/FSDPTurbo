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

"""Backend-dispatched BF16-activation to FP32-output linear projection."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".bf16_fp32_linear_eager", __package__)
import_optional_backend("bf16_fp32_linear", "triton")


def bf16_fp32_linear(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project BF16 activations with an FP32 weight matrix into FP32 logits without full activation cast.

    Args:
        inputs: Input activations shaped ``[tokens, hidden_dim]``.
        weight: Projection weight shaped ``[out_dim, hidden_dim]``.

    Returns:
        FP32 projection output shaped ``[tokens, out_dim]``.
    """
    return dispatch_op("bf16_fp32_linear", inputs, weight)
