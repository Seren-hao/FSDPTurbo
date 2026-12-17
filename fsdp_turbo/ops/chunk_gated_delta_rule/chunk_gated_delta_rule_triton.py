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

"""FLA-backed GDN implementation."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("chunk_gated_delta_rule", "triton", devices=("npu", "cuda"))
def chunk_gated_delta_rule_triton(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, **kwargs: object
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Call FLA chunk GDN through the active accelerator backend."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError as error:
        raise ModuleNotFoundError("Triton GDN requires fla.ops.gated_delta_rule.chunk_gated_delta_rule.") from error

    head_first = kwargs.pop("head_first", False)
    if head_first:
        q, k, v, g, beta = (tensor.transpose(1, 2) for tensor in (q, k, v, g, beta))
    output, state = chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    return (output.transpose(1, 2) if head_first else output), state
