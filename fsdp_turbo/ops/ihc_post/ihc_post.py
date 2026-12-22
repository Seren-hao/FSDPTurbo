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

"""Independent residual stream update."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import ihc_post_eager  # noqa: F401

try:
    from . import ihc_post_ascendc  # noqa: F401
except ImportError:
    pass


def ihc_post(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Add the gated ``[B,S,D]`` sublayer output to each ``[B,S,N,D]`` residual stream."""
    return dispatch_op('ihc_post', hidden_states, residual, post)
