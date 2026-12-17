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

from __future__ import annotations

import torch


def resolve_base_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return the root storage tensor backing ``tensor``."""
    base = tensor
    while base._is_view():
        base = base._base
    return base


def is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is a plain dense tensor with usable storage."""
    return type(tensor) is torch.Tensor  # pylint: disable=unidiomatic-typecheck


def _dtensor_type() -> type | None:
    """Return ``DTensor`` when the optional distributed tensor API exists."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return None
    return DTensor


def is_dtensor_local_state(
    tensor: torch.Tensor,
    module: torch.nn.Module | None,
) -> bool:
    """Return whether ``tensor`` is a local shard of ``module``'s DTensor state."""
    if module is None:
        return False
    dtensor_type = _dtensor_type()
    if dtensor_type is None:
        return False
    base = resolve_base_tensor(tensor)
    for parameter in module.parameters(recurse=False):
        if not isinstance(parameter, dtensor_type):
            continue
        local = parameter.to_local()
        if base is local or base is resolve_base_tensor(local):
            return True
    return False


def is_model_state(
    tensor: torch.Tensor,
    module: torch.nn.Module | None,
) -> bool:
    """Return whether ``tensor`` is model state rather than an activation."""
    if module is None:
        return False
    base = resolve_base_tensor(tensor)
    for parameter in module.parameters(recurse=False):
        if tensor is parameter or base is parameter:
            return True
    for buffer in module.buffers(recurse=False):
        if tensor is buffer or base is buffer:
            return True
    return is_dtensor_local_state(tensor, module)


def region_model_state_tensors(module: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    """Return every parameter/buffer tensor in ``module``'s subtree."""
    return tuple(
        state
        for child in module.modules()
        for state in (
            *child.parameters(recurse=False),
            *child.buffers(recurse=False),
        )
    )
