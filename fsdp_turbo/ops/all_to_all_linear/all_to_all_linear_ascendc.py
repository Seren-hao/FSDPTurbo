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

# Adapted from MindSpeed-MM 696fd72d0abdccc424ac649429e7cd1c3378102f.

"""CANN fused all-to-all and dense projection with an autograd backward."""

import logging
from functools import lru_cache

import torch
import torch.distributed as dist

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.log import log_warning_once

from .all_to_all_linear_eager import _all_to_all_linear as _eager

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _kernels():
    try:
        from torch_npu import npu_all_to_all_matmul, npu_matmul_all_to_all
    except ImportError as error:
        raise ModuleNotFoundError("CANN all-to-all linear requires both fused torch_npu operators") from error
    return npu_all_to_all_matmul, npu_matmul_all_to_all


class _AllToAllLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, group, size, comm_mode):
        all_to_all_matmul, _ = _kernels()
        hcom = group._get_backend(inputs.device).get_hccl_comm_name(dist.get_rank())
        ctx.comm_kwargs = {} if comm_mode is None else {"comm_mode": comm_mode}
        output, exchanged = all_to_all_matmul(
            inputs.contiguous(),
            weight.t(),
            hcom,
            size,
            all2all_out_flag=True,
            **ctx.comm_kwargs,
        )
        ctx.save_for_backward(exchanged, weight)
        ctx.hcom = hcom
        ctx.size = size
        return output

    @staticmethod
    def backward(ctx, grad_output):
        _, matmul_all_to_all = _kernels()
        exchanged, weight = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_input = matmul_all_to_all(grad_output, weight, ctx.hcom, ctx.size, **ctx.comm_kwargs)
        # Match the layout and accumulation order of the linear weight gradient.
        grad_weight = (exchanged.t() @ grad_output).t()
        return grad_input, grad_weight, None, None, None


@register_op("all_to_all_linear", "ascendc", devices=("npu",))
def _all_to_all_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    comm_mode: str | None = None,
) -> torch.Tensor:
    size = dist.get_world_size(group)
    if size not in (2, 4, 8, 16) or inputs.dtype != weight.dtype or inputs.dtype not in (torch.bfloat16, torch.float16):
        return _eager(inputs, weight, group, comm_mode)
    try:
        _kernels()
    except ModuleNotFoundError:
        log_warning_once(logger, "CANN fused all-to-all linear is unavailable; falling back to the eager backend.")
        return _eager(inputs, weight, group, comm_mode)
    return _AllToAllLinear.apply(inputs, weight, group, size, comm_mode)
