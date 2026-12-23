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

from fsdp_turbo.ops.registry import register_op

try:
    import torch_npu
except ImportError:
    torch_npu = None


@register_op('w4a16_grouped_matmul', 'npu')
def w4a16_grouped_matmul_npu(
    x,
    weights,
    bias=None,
    group_list=None,
    group_type=0,
    output_dtype=None,
    group_list_type=0,
    split_item=2,
):
    """Low-precision (W4A16) grouped matmul on Ascend.

    Wraps ``torch_npu.npu_grouped_matmul`` with the W4A16 QAT recipe's
    argument set (``output_dtype``, ``group_type``, ``split_item``).
    """
    return torch_npu.npu_grouped_matmul(
        [x],
        weights,
        bias=bias,
        group_list=group_list,
        group_type=group_type,
        output_dtype=output_dtype,
        group_list_type=group_list_type,
        split_item=split_item,
    )
