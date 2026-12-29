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

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("add_rms_norm_backward", "eager")
def add_rms_norm_backward_eager(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_output: torch.Tensor,
    grad_sum: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the shared input gradient and the RMSNorm weight gradient."""
    norm = (x.float() + residual.float()) * rstd
    weighted = grad_output.float() * weight.float()
    grad = (weighted - norm * (weighted * norm).mean(-1, keepdim=True)) * rstd
    if grad_sum is not None:
        grad = grad + grad_sum.float()
    grad_weight = (grad_output.float() * norm).sum_to_size(weight.shape)
    return grad.to(x.dtype), grad_weight.to(weight.dtype)
