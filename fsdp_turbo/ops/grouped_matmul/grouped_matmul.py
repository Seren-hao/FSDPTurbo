# Copyright 2025 Huawei Technologies Co., Ltd.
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

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".grouped_matmul_eager", __package__)
import_optional_backend("grouped_matmul", "ascendc")


def grouped_matmul(
    inputs: torch.Tensor,
    m_split: torch.Tensor | list[int],
    weights: torch.Tensor,
    weights_layout: str = "linear",
) -> torch.Tensor:
    """
    Grouped matrix multiplication with automatic device dispatch.

    Args:
        inputs: Input tensor
        m_split: Tensor of group sizes. AscendC also accepts a list of integers.
        weights: Weight tensor
        weights_layout: ``"linear"`` (default) expects ``[num_groups, out_dim,
                   in_dim]``; ``"input_major"`` expects ``[num_groups, in_dim,
                   out_dim]`` (the NPU fused layout). The layout is explicit
                   because shape-based detection is ambiguous for square
                   expert weights.

    Returns:
        Result of grouped matrix multiplication
    """
    if weights_layout not in ("linear", "input_major"):
        raise ValueError(f"weights_layout must be 'linear' or 'input_major'; got {weights_layout!r}.")
    return dispatch_op("grouped_matmul", inputs, m_split, weights, weights_layout=weights_layout)
