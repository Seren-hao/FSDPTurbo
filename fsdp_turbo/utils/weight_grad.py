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

"""Vocabulary tiling shared by weight gradient accumulation and scaling."""

import math

import torch


def weight_grad_tile_rows(
    grad_weight: torch.Tensor | None, budget_mb: float | None, *, compute_dtype: torch.dtype | None = None
) -> int | None:
    """Return rows per tile, or None if tiling is disabled or the full gradient fits.

    Budget one tile in MiB at the computation dtype (default: gradient storage dtype).
    A single row is the minimum even when it exceeds the budget.
    """
    if budget_mb is None:
        return None
    if (
        isinstance(budget_mb, bool)
        or not isinstance(budget_mb, (int, float))
        or budget_mb <= 0
        or (isinstance(budget_mb, float) and not math.isfinite(budget_mb))
    ):
        raise ValueError("weight_grad_tile_mb must be a finite positive number in MiB, or None.")
    if grad_weight is None:
        return None
    dtype = grad_weight.dtype if compute_dtype is None else compute_dtype
    row_bytes = grad_weight.size(1) * dtype.itemsize
    if budget_mb >= grad_weight.size(0) * row_bytes / (1024 * 1024):
        return None
    return max(1, int(budget_mb * (1024 * 1024)) // row_bytes)
