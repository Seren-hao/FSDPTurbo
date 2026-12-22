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

"""Map independent streams to the native mHC post kernel."""

import torch
from torch_npu import npu_mhc_post, npu_mhc_post_backward

from fsdp_turbo.ops.registry import register_op


def _post_inputs(hidden_states: torch.Tensor, residual: torch.Tensor, post: torch.Tensor):
    """Build the identity residual mix the shared kernel interface expects."""
    stream_count = residual.shape[-2]
    identity = torch.eye(stream_count, dtype=torch.float32, device=residual.device)
    residual_mix = identity.expand(*residual.shape[:-2], stream_count, stream_count).contiguous()
    return residual_mix, residual.contiguous(), hidden_states.contiguous(), post.float().contiguous()


class _IhcPostBackwardFunction(torch.autograd.Function):
    """Post pass whose backward also runs in the native mHC kernel."""

    @staticmethod
    def forward(ctx, hidden_states, residual, post):
        residual_mix, residual_c, hidden_c, post_c = _post_inputs(hidden_states, residual, post)
        ctx.save_for_backward(residual_c, residual_mix, hidden_c, post_c)
        return npu_mhc_post(residual_c, residual_mix, hidden_c, post_c)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        residual, residual_mix, hidden_states, post = ctx.saved_tensors
        grad_residual, _grad_mix, grad_hidden, grad_post = npu_mhc_post_backward(
            grad_output.contiguous(), residual, residual_mix, hidden_states, post
        )
        return grad_hidden, grad_residual, grad_post


@register_op('ihc_post', 'ascendc', devices=('npu',))
def ihc_post_ascendc(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Add the gated sublayer output onto every residual stream through the native kernel."""
    if hidden_states.dtype != residual.dtype:
        raise ValueError('Fused iHC post requires matching sublayer output and residual dtypes')
    return _IhcPostBackwardFunction.apply(hidden_states, residual, post)
