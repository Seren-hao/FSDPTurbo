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
"""Document boundaries and compression windows shared by V4 packed attention layers."""

from itertools import accumulate, pairwise

import torch


class TNDMetadata:
    """Share validated suffix-query and KV boundaries across layers of one packed forward."""

    def __init__(self, q: list[int], kv: list[int], query_positions: torch.Tensor) -> None:
        """Upload both cumulative lengths once, keeping host lengths for shape checks."""
        if len(q) < 2 or len(q) != len(kv) or q[0] or kv[0]:
            raise ValueError("TND offsets must start at zero and describe the same documents")
        self.query_positions = query_positions
        self.q_bounds = tuple(q)
        self.q_lengths = tuple(b - a for a, b in pairwise(q))
        self.kv_lengths = tuple(b - a for a, b in pairwise(kv))
        if any(n <= 0 or n > k for n, k in zip(self.q_lengths, self.kv_lengths, strict=True)):
            raise ValueError("Each TND query must be a nonempty suffix of its KV sequence")
        self.total_q, self.total_kv = q[-1], kv[-1]
        self.max_q, self.max_kv = max(self.q_lengths), max(self.kv_lengths)
        offsets = torch.tensor([q, kv], dtype=torch.int32, device="cpu").to(query_positions.device, non_blocking=True)
        self.q, self.kv = offsets.unbind()
        self._compressed: dict[int, TNDCompression] = {}

    def compressed(self, ratio: int) -> "TNDCompression":
        """Build document-local compression metadata once for each ratio used."""
        if ratio not in self._compressed:
            self._compressed[ratio] = TNDCompression(self, ratio)
        return self._compressed[ratio]


class TNDCompression:
    """Map complete, non-overlapping windows to the original packed KV tokens."""

    def __init__(self, batch: TNDMetadata, ratio: int) -> None:
        """Drop incomplete tails independently and reset compressed positions per document."""
        if ratio <= 0:
            raise ValueError("TND compression ratio must be positive")
        self.lengths = tuple(n // ratio for n in batch.kv_lengths)
        bounds = list(accumulate(self.lengths, initial=0))
        self.total, self.maximum = bounds[-1], max(self.lengths)
        device = batch.q.device
        residual = [n % ratio for n in batch.kv_lengths]
        data = torch.tensor(bounds + residual, dtype=torch.int32, device="cpu").to(device, non_blocking=True)
        self.cu_seqlens, self.residual = data.split([len(bounds), len(residual)])
        # Repeat group offsets with a known output size to avoid device synchronization.
        groups = torch.arange(self.total, device=device)
        docs = torch.repeat_interleave(torch.diff(self.cu_seqlens).long(), output_size=self.total)
        positions = (groups - self.cu_seqlens.index_select(0, docs)) * ratio
        self.positions = positions.unsqueeze(0)
        self.first = (positions == 0).view(1, -1, 1, 1)
        starts = batch.kv.index_select(0, docs) + positions
        self.tokens = (starts[:, None] + torch.arange(ratio, device=device)).flatten()
