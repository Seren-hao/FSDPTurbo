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
"""Reference independent hyper-connection operators in pure torch."""

import torch
from torch.nn import functional as F

from fsdp_turbo.ops.registry import register_op


@register_op('ihc_pre', 'eager')
def ihc_pre_eager(
    streams: torch.Tensor,
    phi: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    hc_magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the FP32 post gate and the collapsed sublayer input in FP32."""
    stream_count = streams.shape[-2]
    with torch.autocast(device_type=streams.device.type, enabled=False):
        flat = streams.flatten(-2).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
        pre_mix, post_mix = (F.linear(flat, phi.float()) * inv_rms).split(stream_count, dim=-1)
        pre_bias, post_bias = bias.float().split(stream_count, dim=-1)
        pre_alpha, post_alpha = alpha.float().unbind()
        pre = torch.sigmoid(pre_mix * pre_alpha + pre_bias) + hc_eps
        post = hc_magnitude * torch.sigmoid(post_mix * post_alpha + post_bias) + hc_eps
        hidden_states = (pre.unsqueeze(-1) * streams.float()).sum(dim=-2)
    return post, hidden_states.to(streams.dtype)
