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

"""Internal learnable-sink gradient for the BSND sparse attention backend."""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.triton.utils import get_vector_num


@triton.jit
def _sink_backward(out, grad, logits, maximum, denominator, partial, rows, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, rows, tl.num_programs(0) * BLOCK):
        row = start + tl.arange(0, BLOCK)
        offsets = row[:, None] * 512 + tl.arange(0, 512)[None, :]
        value = tl.load(out + offsets).to(tl.float32)
        upstream = tl.load(grad + offsets).to(tl.float32)
        dot = tl.sum(value * upstream, axis=1)
        score = tl.load(logits + row % HEADS)
        probability = tl.exp(score - tl.load(maximum + row)) / tl.load(denominator + row)
        tl.store(partial + row, -dot * probability)


def _sink_grad(out, grad, logits, maximum, denominator):
    # One row per token and head. Only the scalar contributions leave the vector core.
    heads = out.size(-2)
    partial = torch.empty(out.shape[:-1], device=out.device, dtype=torch.float32)
    block = 8
    grid = (min(get_vector_num(), partial.numel() // block),)
    _sink_backward[grid](out, grad, logits, maximum, denominator, partial, partial.numel(), heads, block)
    return partial.sum((0, 1))
