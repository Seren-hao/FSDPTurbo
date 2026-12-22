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

"""Independent residual stream collapse."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import ihc_pre_eager  # noqa: F401

try:
    from . import ihc_pre_ascendc  # noqa: F401
except ImportError:
    pass


def ihc_pre(
    streams: torch.Tensor,
    phi: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    hc_magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse independent residual streams and return the post gate and input.

    ``streams`` is ``[B,S,N,D]``; ``phi`` is ``[2N,N*D]``, ``bias`` is ``[2N]`` and
    ``alpha`` is ``[2]``. Returns an FP32 ``post`` gate ``[B,S,N]`` and the
    collapsed ``[B,S,D]`` sublayer input in the stream dtype.
    """
    kwargs = {'norm_eps': norm_eps, 'hc_eps': hc_eps, 'hc_magnitude': hc_magnitude}
    return dispatch_op('ihc_pre', streams, phi, bias, alpha, **kwargs)
