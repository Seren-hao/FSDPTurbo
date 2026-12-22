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

"""Map independent streams to the native mHC pre kernel."""

import torch
from torch.nn import functional as F
from torch_npu import npu_mhc_pre, npu_mhc_pre_backward

from fsdp_turbo.ops.registry import register_op


def _check_fused_streams(streams: torch.Tensor, hc_magnitude: float) -> None:
    """Validate the layout the fused pre kernel was written for."""
    if streams.shape[-2] != 4:
        raise ValueError(f'Fused iHC pre requires four residual streams, got {streams.shape[-2]}')
    if streams.shape[-1] % 128:
        raise ValueError(f'Fused iHC pre requires a stream width divisible by 128, got {streams.shape[-1]}')
    if hc_magnitude != 2.0:
        raise ValueError(f'Fused iHC pre requires hc_magnitude=2.0, got {hc_magnitude}')
    if streams.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f'Fused iHC pre requires BF16 or FP16 streams, got {streams.dtype}')
    if not streams.is_contiguous():
        raise ValueError('Fused iHC pre requires contiguous streams')


def _pad_parameters(phi: torch.Tensor, bias: torch.Tensor, alpha: torch.Tensor, stream_count: int):
    """Lay the model parameters out for the Sinkhorn-shaped kernel ABI.

    The native kernel expects ``[N*N + 2N, N*D]`` / ``[N*N + 2N]`` / ``[3]``. Hy4
    drops the ``residual_mix`` branch, so the residual rows stay zero and only the
    pre/post rows are filled.
    """
    residual_rows = stream_count * stream_count
    return (
        F.pad(phi.float(), (0, 0, 0, residual_rows)),
        F.pad(alpha.float(), (0, 1)),
        F.pad(bias.float(), (0, residual_rows)),
    )


class _IhcPreFunction(torch.autograd.Function):
    """Autograd bridge for npu_mhc_pre."""

    @staticmethod
    def forward(ctx, streams, phi, bias, alpha, norm_eps, hc_eps):
        phi_pad, alpha_pad, bias_pad = _pad_parameters(phi, bias, alpha, streams.shape[-2])
        hidden, post, residual_mix, inv_rms, mix, pre = npu_mhc_pre(
            streams, phi_pad, alpha_pad, bias_pad, norm_eps=norm_eps, hc_eps=hc_eps, out_flag=1
        )
        ctx.save_for_backward(streams, phi_pad, alpha_pad, inv_rms, mix, pre, post, residual_mix)
        ctx.hc_eps = hc_eps
        ctx.stream_count = streams.shape[-2]
        ctx.param_dtypes = (phi.dtype, bias.dtype, alpha.dtype)
        # The native kernel returns the post gate without the residual epsilon.
        return post.float() + hc_eps, hidden.to(streams.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_post, grad_hidden):
        streams, phi_pad, alpha_pad, inv_rms, mix, pre, post, residual_mix = ctx.saved_tensors
        stream_count = ctx.stream_count
        phi_dtype, bias_dtype, alpha_dtype = ctx.param_dtypes
        grad_residual = torch.zeros_like(residual_mix)
        grad_x, grad_phi, grad_alpha, grad_bias, *_rest = npu_mhc_pre_backward(
            streams,
            phi_pad,
            alpha_pad,
            grad_hidden.contiguous(),
            grad_post.float().contiguous(),
            grad_residual,
            inv_rms,
            mix,
            pre,
            post,
            hc_eps=ctx.hc_eps,
        )
        return (
            grad_x.to(streams.dtype),
            grad_phi[: 2 * stream_count].to(phi_dtype),
            grad_bias[: 2 * stream_count].to(bias_dtype),
            grad_alpha[:2].to(alpha_dtype),
            None,
            None,
        )


@register_op('ihc_pre', 'ascendc', devices=('npu',))
def ihc_pre_ascendc(
    streams: torch.Tensor,
    phi: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    hc_magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one hyper-connection pre pass through the native mHC kernel."""
    _check_fused_streams(streams, hc_magnitude)
    return _IhcPreFunction.apply(streams, phi, bias, alpha, norm_eps, hc_eps)
