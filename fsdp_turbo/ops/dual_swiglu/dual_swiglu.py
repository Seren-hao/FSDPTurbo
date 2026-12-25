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

"""Backend-dispatched dual-input SwiGLU avoiding gate/up concatenation."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".dual_swiglu_eager", __package__)
import_optional_backend("dual_swiglu", "triton")


def dual_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` without concatenating ``gate`` and ``up``.

    Args:
        gate: Gate projection tensor.
        up: Up projection tensor with the same shape as ``gate``.

    Returns:
        Activated tensor with the same shape and dtype as ``gate``.
    """
    return dispatch_op("dual_swiglu", gate, up)
