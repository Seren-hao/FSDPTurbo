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


@register_op("fused_recurrent_gated_delta_rule", "triton", devices=("npu", "cuda"))
def fused_recurrent_gated_delta_rule_triton(*args: object, **kwargs: object) -> tuple[torch.Tensor | None, ...]:
    """Call FLA recurrent GDN through the active accelerator backend."""
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule(*args, **kwargs)


__all__ = ["fused_recurrent_gated_delta_rule_triton"]
