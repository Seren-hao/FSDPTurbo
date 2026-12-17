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

from dataclasses import dataclass

import torch

from .enums import TensorRole


@dataclass(frozen=True)
class TensorMeta:
    """Metadata needed to reconstruct one tensor."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    nbytes: int
    stride: tuple[int, ...]
    storage_offset: int
    storage_nbytes: int | None = None

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> TensorMeta:
        """Build metadata from an existing tensor."""
        try:
            storage_nbytes = int(tensor.untyped_storage().nbytes())
        except Exception:  # noqa: BLE001 - metadata must not break capture
            storage_nbytes = None
        return cls(
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device=tensor.device,
            nbytes=tensor.numel() * tensor.element_size(),
            stride=tuple(tensor.stride()),
            storage_offset=tensor.storage_offset(),
            storage_nbytes=storage_nbytes,
        )


@dataclass(frozen=True)
class ActivationTensor:
    """One tensor plus its role inside an activation."""

    tensor: torch.Tensor
    meta: TensorMeta
    role: TensorRole
    index: int
