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

"""Step5 zero-centered norms and FP32 projection primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from fsdp_turbo.ops.rms_norm import rms_norm


class Step5RMSNorm(nn.Module):
    """Zero-centered RMSNorm used by the released checkpoint."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply zero-centered RMSNorm using the configured backend in FP32."""
        return rms_norm(hidden_states.float(), 1.0 + self.weight.float(), self.variance_epsilon).to(hidden_states.dtype)


class Step5FP32Linear(nn.Linear):
    """Linear with FP32 parameter/compute semantics under FSDP mixed precision."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project inputs and parameters in FP32."""
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(hidden_states.float(), self.weight.float(), bias)


class Step5FP32LayerNorm(nn.LayerNorm):
    """LayerNorm that computes in FP32 even when FSDP casts its inputs."""

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Apply LayerNorm using FP32 parameters and arithmetic."""
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(
            hidden_states.float(),
            self.normalized_shape,
            weight,
            bias,
            self.eps,
        )
