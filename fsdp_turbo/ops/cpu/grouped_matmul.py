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
# Copyright (c) 2021, OpenAI.

from fsdp_turbo.ops.registry import register_op


@register_op('w4a16_grouped_matmul', 'cpu')
def w4a16_grouped_matmul_cpu(
    x,
    weights,
    bias=None,
    group_list=None,
    group_type=0,
    output_dtype=None,
    group_list_type=0,
    split_item=2,
):
    """Low-precision (W4A16) grouped matmul CPU fallback.

    W4A16 relies on the NPU low-precision grouped matmul kernel and the
    NPU float4 dtype, so there is no meaningful CPU implementation. This
    fallback keeps the module importable on non-NPU devices and raises a
    clear error if the W4A16 path is actually exercised on CPU.
    """
    raise NotImplementedError(
        "W4A16 low-precision grouped matmul is only supported on NPU. No CPU fallback is available."
    )
