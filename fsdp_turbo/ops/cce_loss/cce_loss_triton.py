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

"""Triton kernels for CCE vocabulary-tile streaming loss.

Algorithm origin: Apple Cut-Cross-Entropy (ml-cross-entropy), adapted for NPU.
The current stream runs matrix multiplications and a dedicated vector stream runs
Triton kernels. Three tile buffers rotate with events enforcing cross-stream order.
By default, backward recomputes logits from the saved inputs and logsumexp. The
``store_logits`` path instead retains full logits for backward.
"""

import torch
import triton
import triton.language as tl

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.weight_grad import weight_grad_tile_rows


BUFFER_COUNT = 3
_MAX_GRAD_WEIGHT_SCALE_ROWS = 8192
# 192 MiB holds 8192 FP32 rows at hidden size 6144.
_GRAD_WEIGHT_SCALE_TILE_MB = 192

# Stream creation on Ascend is expensive; events are lightweight and created on demand.
_VECTOR_STREAMS = {}


def _get_vector_stream(device):
    key = (device.type, device.index)
    if key not in _VECTOR_STREAMS:
        _VECTOR_STREAMS[key] = torch.accelerator.Stream(device=device)
    return _VECTOR_STREAMS[key]


def _tile_ranges(vocab_size, vocab_tile_size):
    return [(start, min(start + vocab_tile_size, vocab_size)) for start in range(0, vocab_size, vocab_tile_size)]


@triton.jit
def _fwd_tile_kernel(
    TILE,
    Y,
    M,
    S,
    COR,
    N,
    vt,
    V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Merge one tile into online softmax state and extract correct-class logits."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    row_mask = rows < N
    max_in = tl.load(M + rows, mask=row_mask, other=-float("inf"))
    sum_in = tl.load(S + rows, mask=row_mask, other=0.0)
    labels = tl.load(Y + rows, mask=row_mask, other=IGNORE_INDEX).to(tl.int32)

    tile_max = tl.full((BR,), -float("inf"), tl.float32)
    tile_sum = tl.zeros((BR,), tl.float32)
    correct = tl.zeros((BR,), tl.float32)
    local_labels = labels - V0
    for start in range(0, vt, BV):
        offsets = start + tl.arange(0, BV)
        mask = row_mask[:, None] & (offsets < vt)[None, :]
        logits = tl.load(
            TILE + rows[:, None] * stride_tn + offsets[None, :],
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        new_max = tl.maximum(tile_max, tl.max(logits, axis=1))
        tile_sum = tile_sum * tl.exp(tile_max - new_max) + tl.sum(tl.exp(logits - new_max[:, None]), axis=1)
        tile_max = new_max
        correct += tl.sum(tl.where(offsets[None, :] == local_labels[:, None], logits, 0.0), axis=1)

    merged_max = tl.maximum(max_in, tile_max)
    merged_sum = sum_in * tl.exp(max_in - merged_max) + tile_sum * tl.exp(tile_max - merged_max)
    tl.store(M + rows, merged_max, mask=row_mask)
    tl.store(S + rows, merged_sum, mask=row_mask)
    valid = (labels != IGNORE_INDEX) & (local_labels >= 0) & (local_labels < vt)
    previous = tl.load(COR + rows, mask=row_mask, other=0.0)
    tl.store(COR + rows, previous + tl.where(valid, correct, 0.0), mask=row_mask)


@triton.jit
def _fwd_tile_store_kernel(
    TILE,
    G,
    Y,
    M,
    S,
    COR,
    N,
    vt,
    V0,
    stride_tn,
    stride_gn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Run forward online softmax and save each tile in the hidden dtype."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    row_mask = rows < N
    rows64 = rows.to(tl.int64)
    max_in = tl.load(M + rows, mask=row_mask, other=-float("inf"))
    sum_in = tl.load(S + rows, mask=row_mask, other=0.0)
    labels = tl.load(Y + rows, mask=row_mask, other=IGNORE_INDEX).to(tl.int32)

    tile_max = tl.full((BR,), -float("inf"), tl.float32)
    tile_sum = tl.zeros((BR,), tl.float32)
    correct = tl.zeros((BR,), tl.float32)
    local_labels = labels - V0
    for start in range(0, vt, BV):
        offsets = start + tl.arange(0, BV)
        mask = row_mask[:, None] & (offsets < vt)[None, :]
        logits = tl.load(
            TILE + rows[:, None] * stride_tn + offsets[None, :],
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        tl.store(
            G + rows64[:, None] * stride_gn + (V0 + offsets)[None, :],
            logits.to(G.dtype.element_ty),
            mask=mask,
        )
        new_max = tl.maximum(tile_max, tl.max(logits, axis=1))
        tile_sum = tile_sum * tl.exp(tile_max - new_max) + tl.sum(tl.exp(logits - new_max[:, None]), axis=1)
        tile_max = new_max
        correct += tl.sum(tl.where(offsets[None, :] == local_labels[:, None], logits, 0.0), axis=1)

    merged_max = tl.maximum(max_in, tile_max)
    merged_sum = sum_in * tl.exp(max_in - merged_max) + tile_sum * tl.exp(tile_max - merged_max)
    tl.store(M + rows, merged_max, mask=row_mask)
    tl.store(S + rows, merged_sum, mask=row_mask)
    valid = (labels != IGNORE_INDEX) & (local_labels >= 0) & (local_labels < vt)
    previous = tl.load(COR + rows, mask=row_mask, other=0.0)
    tl.store(COR + rows, previous + tl.where(valid, correct, 0.0), mask=row_mask)


@triton.jit
def _bwd_tile_load_kernel(
    G,
    TILE,
    Y,
    LSE,
    N,
    vt,
    V0,
    stride_gn,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Load a saved tile and write softmax-minus-onehot into a contiguous slot."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    row_mask = rows < N
    rows64 = rows.to(tl.int64)
    labels = tl.load(Y + rows, mask=row_mask, other=IGNORE_INDEX).to(tl.int32)
    logsumexp = tl.load(LSE + rows, mask=row_mask, other=0.0)
    local_labels = labels - V0
    valid = (labels != IGNORE_INDEX) & row_mask

    for start in range(0, vt, BV):
        offsets = start + tl.arange(0, BV)
        mask = row_mask[:, None] & (offsets < vt)[None, :]
        logits = tl.load(
            G + rows64[:, None] * stride_gn + (V0 + offsets)[None, :],
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        probabilities = tl.exp(logits - logsumexp[:, None])
        probabilities = tl.where(offsets[None, :] == local_labels[:, None], probabilities - 1.0, probabilities)
        probabilities = tl.where(valid[:, None], probabilities, 0.0)
        tl.store(
            TILE + rows[:, None] * stride_tn + offsets[None, :],
            probabilities.to(TILE.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _bwd_tile_kernel(
    TILE,
    Y,
    LSE,
    N,
    vt,
    V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Write softmax-minus-onehot back into a recomputed logits tile.

    In-place kernels cannot use triton.autotune because repeated tuning runs would
    read gradients instead of the original logits.
    """
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    row_mask = rows < N
    labels = tl.load(Y + rows, mask=row_mask, other=IGNORE_INDEX).to(tl.int32)
    logsumexp = tl.load(LSE + rows, mask=row_mask, other=0.0)
    local_labels = labels - V0
    valid = (labels != IGNORE_INDEX) & row_mask

    for start in range(0, vt, BV):
        offsets = start + tl.arange(0, BV)
        mask = row_mask[:, None] & (offsets < vt)[None, :]
        logits = tl.load(
            TILE + rows[:, None] * stride_tn + offsets[None, :],
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        probabilities = tl.exp(logits - logsumexp[:, None])
        probabilities = tl.where(offsets[None, :] == local_labels[:, None], probabilities - 1.0, probabilities)
        probabilities = tl.where(valid[:, None], probabilities, 0.0)
        tl.store(
            TILE + rows[:, None] * stride_tn + offsets[None, :],
            probabilities.to(TILE.dtype.element_ty),
            mask=mask,
        )


def _scale_grad_weight_(grad_weight, grad_output):
    # A full matrix may fit the byte budget and still exceed the row cap.
    budget_rows = weight_grad_tile_rows(
        grad_weight,
        _GRAD_WEIGHT_SCALE_TILE_MB,
        compute_dtype=torch.promote_types(grad_weight.dtype, grad_output.dtype),
    )
    tile_rows = min(_MAX_GRAD_WEIGHT_SCALE_ROWS, budget_rows or grad_weight.size(0))
    if tile_rows >= grad_weight.size(0):
        grad_weight.mul_(grad_output)
        return
    for chunk in grad_weight.split(tile_rows, dim=0):
        chunk.mul_(grad_output)


class _ChunkLossCceFused(torch.autograd.Function):
    """Stream vocabulary tiles through a dual-stream CCE autograd function."""

    @staticmethod
    def forward(
        ctx, hidden_states, head_weight, shift_labels, vt, ignore_index, store_logits, enable_dynamic_weight_grad_tiling
    ):
        hidden = hidden_states.contiguous()
        weight = head_weight.contiguous()
        labels = shift_labels.contiguous()
        token_count, _ = hidden.shape
        vocab_size = weight.shape[0]
        device = hidden.device

        running_max = torch.full((token_count,), -float("inf"), dtype=torch.float32, device=device)
        running_sum = torch.zeros(token_count, dtype=torch.float32, device=device)
        correct = torch.zeros(token_count, dtype=torch.float32, device=device)
        logits_buffer = (
            torch.empty(token_count, vocab_size, dtype=hidden.dtype, device=device) if store_logits else None
        )

        tiles = _tile_ranges(vocab_size, vt)
        current_stream = torch.accelerator.current_stream(device)
        vector_stream = _get_vector_stream(device)
        slots = [torch.empty(token_count, vt, dtype=hidden.dtype, device=device) for _ in range(BUFFER_COUNT)]
        matmul_events = [torch.accelerator.Event() for _ in tiles]
        kernel_events = [torch.accelerator.Event() for _ in tiles]

        for index, (start, stop) in enumerate(tiles):
            if index >= BUFFER_COUNT:
                current_stream.wait_event(kernel_events[index - BUFFER_COUNT])
            if stop - start == vt:
                torch.mm(hidden, weight[start:stop].t(), out=slots[index % BUFFER_COUNT])
            else:
                slots[index % BUFFER_COUNT] = hidden @ weight[start:stop].t()
            matmul_events[index].record(current_stream)

            with torch.accelerator.stream(vector_stream):
                vector_stream.wait_event(matmul_events[index])
                tile = slots[index % BUFFER_COUNT]
                if store_logits:
                    _fwd_tile_store_kernel[(triton.cdiv(token_count, 32),)](
                        tile,
                        logits_buffer,
                        labels,
                        running_max,
                        running_sum,
                        correct,
                        token_count,
                        stop - start,
                        start,
                        tile.stride(0),
                        logits_buffer.stride(0),
                        IGNORE_INDEX=ignore_index,
                        BR=32,
                        BV=256,
                        num_warps=8,
                    )
                else:
                    _fwd_tile_kernel[(triton.cdiv(token_count, 32),)](
                        tile,
                        labels,
                        running_max,
                        running_sum,
                        correct,
                        token_count,
                        stop - start,
                        start,
                        tile.stride(0),
                        IGNORE_INDEX=ignore_index,
                        BR=32,
                        BV=256,
                        num_warps=8,
                    )
                kernel_events[index].record(vector_stream)

        current_stream.wait_event(kernel_events[-1])
        logsumexp = running_max + torch.log(running_sum)
        valid = labels != ignore_index
        loss = torch.where(valid, logsumexp - correct, torch.zeros_like(logsumexp)).sum()

        ctx.save_for_backward(
            hidden if not store_logits or ctx.needs_input_grad[1] else None,
            weight if not store_logits or ctx.needs_input_grad[0] else None,
            labels,
            logsumexp,
            logits_buffer,
        )
        ctx.hidden_shape = hidden.shape
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.vt = vt
        ctx.ignore_index = ignore_index
        ctx.store_logits = store_logits
        ctx.enable_dynamic_weight_grad_tiling = enable_dynamic_weight_grad_tiling
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, labels, logsumexp, logits_buffer = ctx.saved_tensors
        token_count, hidden_size = ctx.hidden_shape
        vocab_size = ctx.weight_shape[0]
        vt = ctx.vt
        device = labels.device
        store_logits = ctx.store_logits

        tiles = _tile_ranges(vocab_size, vt)
        current_stream = torch.accelerator.current_stream(device)
        vector_stream = _get_vector_stream(device)
        if store_logits:
            start_event = torch.accelerator.Event()
            start_event.record(current_stream)

        grad_hidden = (
            torch.zeros(token_count, hidden_size, dtype=torch.float32, device=device)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weight = (
            torch.empty(vocab_size, hidden_size, dtype=ctx.weight_dtype, device=device)
            if ctx.needs_input_grad[1]
            else None
        )
        slots = [torch.empty(token_count, vt, dtype=ctx.hidden_dtype, device=device) for _ in range(BUFFER_COUNT)]
        matmul_events = None if store_logits else [torch.accelerator.Event() for _ in tiles]
        kernel_events = [torch.accelerator.Event() for _ in tiles]
        gradient_events = [torch.accelerator.Event() for _ in tiles] if store_logits else None

        if not store_logits:
            start, stop = tiles[0]
            if stop - start == vt:
                torch.mm(hidden, weight[start:stop].t(), out=slots[0])
            else:
                slots[0] = hidden @ weight[start:stop].t()
            matmul_events[0].record(current_stream)
        else:
            with torch.accelerator.stream(vector_stream):
                vector_stream.wait_event(start_event)

        for index, (start, stop) in enumerate(tiles):
            if not store_logits and index + 1 < len(tiles):
                next_start, next_stop = tiles[index + 1]
                slot = slots[(index + 1) % BUFFER_COUNT]
                if next_stop - next_start == vt:
                    torch.mm(hidden, weight[next_start:next_stop].t(), out=slot)
                else:
                    slots[(index + 1) % BUFFER_COUNT] = hidden @ weight[next_start:next_stop].t()
                matmul_events[index + 1].record(current_stream)

            with torch.accelerator.stream(vector_stream):
                tile = slots[index % BUFFER_COUNT]
                if store_logits:
                    if index >= BUFFER_COUNT:
                        vector_stream.wait_event(gradient_events[index - BUFFER_COUNT])
                    _bwd_tile_load_kernel[(triton.cdiv(token_count, 32),)](
                        logits_buffer,
                        tile,
                        labels,
                        logsumexp,
                        token_count,
                        stop - start,
                        start,
                        logits_buffer.stride(0),
                        tile.stride(0),
                        IGNORE_INDEX=ctx.ignore_index,
                        BR=32,
                        BV=256,
                        num_warps=8,
                    )
                else:
                    vector_stream.wait_event(matmul_events[index])
                    _bwd_tile_kernel[(triton.cdiv(token_count, 32),)](
                        tile,
                        labels,
                        logsumexp,
                        token_count,
                        stop - start,
                        start,
                        tile.stride(0),
                        IGNORE_INDEX=ctx.ignore_index,
                        BR=32,
                        BV=256,
                        num_warps=8,
                    )
                kernel_events[index].record(vector_stream)

            current_stream.wait_event(kernel_events[index])
            tile = slots[index % BUFFER_COUNT]
            if stop - start < vt:
                tile = tile[:, : stop - start]
            if grad_weight is not None:
                torch.mm(tile.t(), hidden, out=grad_weight[start:stop])
            if grad_hidden is not None:
                torch.addmm(grad_hidden, tile, weight[start:stop], out=grad_hidden)
            if store_logits:
                gradient_events[index].record(current_stream)

        if ctx.enable_dynamic_weight_grad_tiling:
            # Drop the prefetch alias as well as the rotating buffers before scaling.
            if not store_logits and len(tiles) > 1:
                del slot
            del tile, slots
            if grad_hidden is not None:
                grad_hidden.mul_(grad_output)
                grad_hidden = grad_hidden.to(ctx.hidden_dtype)
            if grad_weight is not None:
                _scale_grad_weight_(grad_weight, grad_output)
        else:
            # Preserve the original rounding order and out-of-place scaling.
            if grad_hidden is not None:
                grad_hidden = grad_hidden.to(ctx.hidden_dtype)
                grad_hidden = grad_hidden * grad_output
            if grad_weight is not None:
                grad_weight = grad_weight * grad_output
        return grad_hidden, grad_weight, None, None, None, None, None


@register_op("cce_loss", "triton", devices=("npu",))
def cce_loss_triton(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    vocab_tile_size: int = 4096,
    ignore_index: int = -100,
    store_logits: bool = False,
    enable_dynamic_weight_grad_tiling: bool = False,
) -> torch.Tensor:
    """Compute summed CCE with dual-stream vocabulary tiles on NPU."""
    return _ChunkLossCceFused.apply(
        hidden_states,
        head_weight,
        shift_labels,
        vocab_tile_size,
        ignore_index,
        store_logits,
        enable_dynamic_weight_grad_tiling,
    )
