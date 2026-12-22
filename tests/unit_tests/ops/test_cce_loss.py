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

"""Numerical, allocation, and stream-ordering tests for CCE loss."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused import chunk_loss_cce_fused
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.utils.env import env_flag
from fsdp_turbo.utils.weight_grad import weight_grad_tile_rows


IGNORE_INDEX = -100
SEED = 42
# Allow 85% overhead for temporary buffers while staying below two full BF16 weight gradients.
_BACKWARD_PEAK_MEMORY_RATIO_LIMIT = 1.85


def _relative_error(actual, expected):
    actual = actual.float().cpu()
    expected = expected.float().cpu()
    return ((actual - expected).norm() / (expected.norm() + 1e-12)).item()


def _run_cpu_loss(hidden_states, head_weight, shift_labels, store_logits):
    hidden = hidden_states.detach().clone().requires_grad_(True)
    weight = head_weight.detach().clone().requires_grad_(True)
    loss = chunk_loss_cce_fused(hidden, weight, shift_labels, vt=2, store_logits=store_logits)
    loss.backward()
    return loss.detach(), hidden.grad, weight.grad


@pytest.mark.parametrize("store_logits", [False, True])
def test_eager_dispatch_matches_torch(store_logits):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Check eager dispatch, ignored labels, and store_logits API compatibility.
    Remarks: Runs on CPU by default.
    """
    torch.manual_seed(SEED)
    hidden_states = torch.randn(2, 3, 4)
    head_weight = torch.randn(5, 4)
    shift_labels = torch.tensor([[0, 1, IGNORE_INDEX], [2, 3, 4]])

    actual = _run_cpu_loss(hidden_states, head_weight, shift_labels, store_logits)
    hidden = hidden_states.detach().clone().requires_grad_(True)
    weight = head_weight.detach().clone().requires_grad_(True)
    logits = F.linear(hidden, weight).float()
    expected_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
    )
    expected_loss.backward()

    torch.testing.assert_close(actual[0], expected_loss.detach())
    torch.testing.assert_close(actual[1], hidden.grad)
    torch.testing.assert_close(actual[2], weight.grad)


@pytest.mark.parametrize("store_logits", [False, True])
def test_all_ignored_returns_zero_gradients(store_logits):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Check that fully ignored inputs retain a zero-valued autograd path.
    Remarks: Runs on CPU by default.
    """
    hidden_states = torch.randn(2, 4, requires_grad=True)
    head_weight = torch.randn(6, 4, requires_grad=True)
    shift_labels = torch.full((2,), IGNORE_INDEX)

    loss = chunk_loss_cce_fused(hidden_states, head_weight, shift_labels, store_logits=store_logits)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.count_nonzero(hidden_states.grad) == 0
    assert torch.count_nonzero(head_weight.grad) == 0


@pytest.fixture(name="npu_device")
def fixture_npu_device():
    """Initialize the accelerator proxy without importing vendor modules in the test."""
    set_accelerator_compatible()
    set_ops_backend_config({})
    device = torch.accelerator.current_accelerator()
    assert device is not None and device.type == "npu", "RUN_NPU_TESTS=1 requires an NPU backend"
    assert torch.accelerator.is_available(), "RUN_NPU_TESTS=1 requires an available NPU"
    return device


def _make_npu_inputs(device, batch=2, sequence=16, hidden_size=128, vocab_size=5000, ignore_ratio=0.3):
    torch.manual_seed(SEED)
    hidden = torch.randn(batch, sequence, hidden_size, device=device, dtype=torch.bfloat16)
    weight = (torch.randn(vocab_size, hidden_size, device=device, dtype=torch.float32) * 0.02).bfloat16()
    labels = torch.randint(0, vocab_size, (batch, sequence), device=device)
    ignore_count = int(batch * sequence * ignore_ratio)
    if ignore_count:
        indices = torch.randperm(batch * sequence, device=device)[:ignore_count]
        labels.reshape(-1)[indices] = IGNORE_INDEX
    return hidden, weight, labels


def _run_npu_fused(
    hidden_states,
    head_weight,
    shift_labels,
    store_logits,
    vt=1024,
    seq_chunk_size=None,
    sync_device=True,
    enable_dynamic_weight_grad_tiling=False,
):
    hidden = hidden_states.detach().clone().requires_grad_(True)
    weight = head_weight.detach().clone().requires_grad_(True)
    loss = chunk_loss_cce_fused(
        hidden,
        weight,
        shift_labels,
        vt=vt,
        ignore_index=IGNORE_INDEX,
        seq_chunk_size=seq_chunk_size,
        enable_dynamic_weight_grad_tiling=enable_dynamic_weight_grad_tiling,
        store_logits=store_logits,
    )
    normalizer = (shift_labels != IGNORE_INDEX).sum()
    loss = loss / normalizer
    loss.backward()
    loss = loss.detach().float()
    hidden_grad = hidden.grad.float()
    weight_grad = weight.grad.float()
    if sync_device:
        torch.accelerator.synchronize()
        return loss.cpu(), hidden_grad.cpu(), weight_grad.cpu()
    return loss, hidden_grad, weight_grad


def _run_npu_torch(hidden_states, head_weight, shift_labels):
    hidden = hidden_states.detach().clone().requires_grad_(True)
    weight = head_weight.detach().clone().requires_grad_(True)
    logits = F.linear(hidden, weight).float()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
    )
    loss = loss / (shift_labels != IGNORE_INDEX).sum()
    loss.backward()
    torch.accelerator.synchronize()
    return loss.detach().float().cpu(), hidden.grad.float().cpu(), weight.grad.float().cpu()


@pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("need_hidden,need_weight", [(True, False), (False, True), (False, False)])
def test_npu_frozen_inputs_skip_tile_gradients(store_logits, dynamic, need_hidden, need_weight, npu_device):
    """Check saved tensors and gradient matmuls for frozen inputs and a partial vocabulary tile."""
    hidden, weight, labels = _make_npu_inputs(npu_device)
    expected, grad_hidden, grad_weight = _run_npu_fused(
        hidden, weight, labels, store_logits, enable_dynamic_weight_grad_tiling=dynamic
    )
    hidden.requires_grad_(need_hidden)
    weight.requires_grad_(need_weight)
    loss = chunk_loss_cce_fused(
        hidden, weight, labels, vt=1024, store_logits=store_logits, enable_dynamic_weight_grad_tiling=dynamic
    )
    actual = loss / labels.ne(IGNORE_INDEX).sum()
    torch.testing.assert_close(actual.detach().cpu(), expected)
    if not need_hidden and not need_weight:
        assert not actual.requires_grad
        return

    saved_hidden, saved_weight = loss.grad_fn.saved_tensors[:2]
    assert (saved_hidden is not None) == (not store_logits or need_weight)
    assert (saved_weight is not None) == (not store_logits or need_hidden)
    with patch.object(torch, "mm", wraps=torch.mm) as mm, patch.object(torch, "addmm", wraps=torch.addmm) as addmm:
        actual.backward()
    assert addmm.called == need_hidden
    assert any(call.args[1].size(1) == hidden.size(-1) for call in mm.call_args_list) == need_weight
    for tensor, reference in ((hidden, grad_hidden), (weight, grad_weight)):
        if tensor.requires_grad:
            torch.testing.assert_close(tensor.grad.float().cpu(), reference)
        else:
            assert tensor.grad is None


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
def test_npu_store_logits_matches_recompute(monkeypatch, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Compare stored-logit and recompute paths over tail tiles and slot reuse.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    hidden, weight, labels = _make_npu_inputs(npu_device)
    mm_calls = 0
    real_mm = torch.mm

    def counted_mm(*args, **kwargs):
        nonlocal mm_calls
        mm_calls += 1
        return real_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "mm", counted_mm)
    recompute = _run_npu_fused(hidden, weight, labels, store_logits=False)
    recompute_mm_calls = mm_calls
    mm_calls = 0
    stored = _run_npu_fused(hidden, weight, labels, store_logits=True)

    for stored_value, recompute_value in zip(stored, recompute):
        assert torch.equal(stored_value, recompute_value)
    assert recompute_mm_calls - mm_calls == weight.shape[0] // 1024


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
def test_npu_store_logits_skips_allocation_without_grad(monkeypatch, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Check that no_grad evaluation does not allocate the retained logits buffer.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    hidden, weight, labels = _make_npu_inputs(
        npu_device, batch=1, sequence=8, hidden_size=64, vocab_size=1000, ignore_ratio=0.0
    )
    hidden.requires_grad_(True)
    weight.requires_grad_(True)
    logits_shape = (labels.numel(), weight.shape[0])
    allocations = []
    real_empty = torch.empty

    def tracked_empty(*args, **kwargs):
        allocations.append(tuple(args))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", tracked_empty)
    chunk_loss_cce_fused(hidden, weight, labels, store_logits=True)
    assert logits_shape in allocations

    allocations.clear()
    with torch.no_grad():
        chunk_loss_cce_fused(hidden, weight, labels, store_logits=True)
    torch.accelerator.synchronize()
    assert logits_shape not in allocations


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
def test_npu_sequence_chunking(store_logits, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Compare outer token chunking with a single CCE invocation.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    hidden, weight, labels = _make_npu_inputs(
        npu_device, batch=1, sequence=64, hidden_size=256, vocab_size=2048, ignore_ratio=0.1
    )
    single = _run_npu_fused(hidden, weight, labels, store_logits=store_logits)
    chunked = _run_npu_fused(hidden, weight, labels, store_logits=store_logits, seq_chunk_size=16)

    assert _relative_error(chunked[0], single[0]) < 1e-4
    assert _relative_error(chunked[1], single[1]) < 1e-3
    assert _relative_error(chunked[2], single[2]) < 5e-2


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
def test_npu_matches_torch_golden(store_logits, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Compare both CCE backward modes with an independent FP32 PyTorch reference.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    hidden, weight, labels = _make_npu_inputs(
        npu_device, batch=1, sequence=16, hidden_size=128, vocab_size=4096, ignore_ratio=0.05
    )
    actual = _run_npu_fused(hidden, weight, labels, store_logits=store_logits, vt=4096)
    expected = _run_npu_torch(hidden, weight, labels)

    assert _relative_error(actual[0], expected[0]) < 5e-2
    assert _relative_error(actual[1], expected[1]) < 1e-1
    assert _relative_error(actual[2], expected[2]) < 1e-1


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
def test_npu_grad_hidden_zero_init_order(store_logits, monkeypatch, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Delay grad_hidden zero initialization and check exact analytical gradients.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    token_count, hidden_size, vocab_size = 32, 128, 256
    hidden = torch.ones(token_count, hidden_size, device=npu_device, dtype=torch.bfloat16)
    weight = torch.zeros(vocab_size, hidden_size, device=npu_device, dtype=torch.bfloat16)
    weight[0, 0], weight[0, 1] = 1, -1
    weight[1, 0], weight[1, 1] = -1, 1
    labels = torch.zeros(token_count, device=npu_device, dtype=torch.int64)

    expected = torch.zeros(token_count, hidden_size, dtype=torch.float32)
    expected[:, 0] = -1
    expected[:, 1] = 1

    def run_backward():
        hidden_input = hidden.detach().clone().requires_grad_(True)
        weight_input = weight.detach().clone().requires_grad_(True)
        loss = chunk_loss_cce_fused(hidden_input, weight_input, labels, vt=vocab_size, store_logits=store_logits)
        loss.backward()
        torch.accelerator.synchronize()
        return hidden_input.grad.detach().float().cpu()

    control = run_backward()
    assert torch.equal(control, expected)

    delay_size = 8192
    delay_a = torch.randn(delay_size, delay_size, device=npu_device, dtype=torch.bfloat16)
    delay_b = torch.randn(delay_size, delay_size, device=npu_device, dtype=torch.bfloat16)
    delay_out = torch.empty(delay_size, delay_size, device=npu_device, dtype=torch.bfloat16)
    real_zeros = torch.zeros
    triggered = False

    def delayed_zeros(*args, **kwargs):
        nonlocal triggered
        shape = tuple(args[:2]) if len(args) >= 2 and all(isinstance(value, int) for value in args[:2]) else None
        if not triggered and shape == (token_count, hidden_size) and kwargs.get("dtype") is torch.float32:
            triggered = True
            for _ in range(8):
                torch.mm(delay_a, delay_b, out=delay_out)
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", delayed_zeros)
    actual = run_backward()
    assert triggered
    assert torch.equal(actual, expected)


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
def test_npu_non_default_current_stream(store_logits, npu_device):
    """
    Author: LinMingZhe
    Date: 2026-12-08
    Description: Check forward, backward, and downstream reads on a non-default current stream.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    hidden, weight, labels = _make_npu_inputs(
        npu_device, batch=1, sequence=16, hidden_size=128, vocab_size=2560, ignore_ratio=0.1
    )
    expected = _run_npu_fused(hidden, weight, labels, store_logits=store_logits)
    compute_stream = torch.accelerator.Stream(device=npu_device)
    with torch.accelerator.stream(compute_stream):
        actual = _run_npu_fused(hidden, weight, labels, store_logits=store_logits, sync_device=False)
    compute_stream.synchronize()
    actual = tuple(value.cpu() for value in actual)

    for actual_value, expected_value in zip(actual, expected):
        assert torch.equal(actual_value, expected_value)


@pytest.mark.parametrize(
    "options", [{}, {"enable_dynamic_weight_grad_tiling": False}, {"enable_dynamic_weight_grad_tiling": True}]
)
@pytest.mark.parametrize("seq_chunk_size", [None, 2])
def test_cce_tiling_dispatch(monkeypatch, options, seq_chunk_size):
    """Forward the opt-in flag to every token chunk, defaulting to fixed rows."""
    calls = []

    def record_dispatch(*args, **kwargs):
        calls.append(kwargs["enable_dynamic_weight_grad_tiling"])
        return torch.tensor(0.0)

    monkeypatch.setattr("fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused.cce_loss", record_dispatch)
    chunk_loss_cce_fused(
        torch.ones(4, 2), torch.ones(3, 2), torch.zeros(4, dtype=torch.long), seq_chunk_size=seq_chunk_size, **options
    )
    assert calls == [options.get("enable_dynamic_weight_grad_tiling", False)] * (2 if seq_chunk_size else 1)


@pytest.mark.parametrize(("hidden_size", "rows"), [(2048, 24576), (6144, 8192), (16384, 3072)])
def test_weight_grad_tile_compute_dtype(hidden_size, rows):
    """The same BF16 gradient fits half as many rows when scaling in FP32."""
    grad_weight = torch.empty(65536, hidden_size, dtype=torch.bfloat16, device="meta")
    assert weight_grad_tile_rows(grad_weight, 192, compute_dtype=torch.float32) == rows
    assert weight_grad_tile_rows(grad_weight, 192) == 2 * rows
    assert weight_grad_tile_rows(grad_weight[:rows], 192, compute_dtype=torch.float32) is None
    assert weight_grad_tile_rows(grad_weight[: rows + 1], 192, compute_dtype=torch.float32) == rows


@pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
@pytest.mark.parametrize(("hidden_size", "expected_rows"), [(4096, 8192), (8192, 6144)])
def test_npu_backward_scales_grad_weight_in_place(store_logits, hidden_size, expected_rows, monkeypatch, npu_device):
    """
    Author: yeqm
    Date: 2026-12-15
    Description: Check chunked in-place grad_weight scaling preserves dtype, accuracy, and low peak memory.
    Remarks: Set RUN_NPU_TESTS=1 on an idle NPU with compatible CANN.
    """
    from fsdp_turbo.ops.cce_loss import cce_loss_triton

    # Exercise a tail for both the row cap and the byte budget.
    vocab_size = 40960 + 128
    hidden, weight, labels = _make_npu_inputs(
        npu_device, batch=1, sequence=16, hidden_size=hidden_size, vocab_size=vocab_size, ignore_ratio=0.1
    )
    # Warm up Triton kernels before measuring backward peak allocation.
    _run_npu_fused(hidden, weight, labels, store_logits=store_logits, vt=1024, enable_dynamic_weight_grad_tiling=True)

    # Capture raw backward return dtypes before autograd can silently cast leaf gradients.
    raw_return_dtypes = []
    real_backward = cce_loss_triton._ChunkLossCceFused.backward
    tile_rows = []

    real_split = torch.Tensor.split

    def record_split(tensor, split_size, dim=0):
        if tensor.shape == weight.shape and dim == 0:
            tile_rows.append(split_size)
        return real_split(tensor, split_size, dim)

    monkeypatch.setattr(torch.Tensor, "split", record_split)

    def tracked_backward(ctx, grad_output):
        grads = real_backward(ctx, grad_output)
        raw_return_dtypes.append((grads[0].dtype, grads[1].dtype))
        return grads

    monkeypatch.setattr(cce_loss_triton._ChunkLossCceFused, "backward", staticmethod(tracked_backward))

    hidden_input = hidden.detach().clone().requires_grad_(True)
    weight_input = weight.detach().clone().requires_grad_(True)
    loss = chunk_loss_cce_fused(
        hidden_input,
        weight_input,
        labels,
        vt=1024,
        ignore_index=IGNORE_INDEX,
        store_logits=store_logits,
        enable_dynamic_weight_grad_tiling=True,
    )
    loss = loss / (labels != IGNORE_INDEX).sum()
    torch.accelerator.synchronize()
    allocated_before_backward = torch.accelerator.memory_allocated(npu_device)
    torch.accelerator.reset_peak_memory_stats(npu_device)

    loss.backward()
    torch.accelerator.synchronize()
    peak_backward_delta = torch.accelerator.max_memory_allocated(npu_device) - allocated_before_backward

    grad_weight_bf16_bytes = vocab_size * hidden_size * weight_input.element_size()
    assert tile_rows == [expected_rows]
    assert raw_return_dtypes == [(hidden_input.dtype, weight_input.dtype)]
    assert peak_backward_delta < int(_BACKWARD_PEAK_MEMORY_RATIO_LIMIT * grad_weight_bf16_bytes)

    # Only weight scaling is bitwise comparable: hidden gradients round in a different order.
    _, _, unchunked_weight_grad = _run_npu_fused(hidden, weight, labels, store_logits=store_logits, vt=1024)
    assert tile_rows == [expected_rows]
    assert torch.equal(weight_input.grad.float().cpu(), unchunked_weight_grad)


@pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires an idle NPU and compatible CANN")
def test_npu_weight_grad_row_cap_when_matrix_fits(monkeypatch, npu_device):
    """A matrix below the byte budget still respects the independent row cap."""
    from fsdp_turbo.ops.cce_loss import cce_loss_triton

    weight = torch.ones(8193, 64, dtype=torch.bfloat16, device=npu_device)
    scale = torch.tensor(0.75, device=npu_device)
    real_split = torch.Tensor.split
    sizes = []

    def record_split(tensor, split_size, dim=0):
        tiles = real_split(tensor, split_size, dim)
        sizes.extend(tile.size(0) for tile in tiles)
        return tiles

    monkeypatch.setattr(torch.Tensor, "split", record_split)
    cce_loss_triton._scale_grad_weight_(weight, scale)
    assert sizes == [8192, 1]
    assert torch.equal(weight, torch.full_like(weight, 0.75))


@pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires an idle NPU and compatible CANN")
@pytest.mark.parametrize("store_logits", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_npu_grad_hidden_scaling_order(store_logits, dynamic, npu_device):
    """Compare cast-before-scale and scale-before-cast on the same analytical FP32 gradient."""
    token_count, hidden_size, vocab_size = 32, 128, 256
    hidden = torch.zeros(
        token_count,
        hidden_size,
        device=npu_device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    labels = torch.zeros(token_count, device=npu_device, dtype=torch.int64)
    weight = torch.zeros(vocab_size, hidden_size, dtype=torch.bfloat16)
    # Sweep both sides of a BF16 rounding boundary with exactly representable weights.
    weight[1, : hidden_size // 2] = 1
    weight[1, hidden_size // 2 :] = -1
    weight[2] = torch.arange(-64, 64, dtype=torch.float32) / 16384

    # Zero logits give uniform probabilities, so each unscaled gradient is mean(W) - W[label].
    unscaled = (weight.float().mean(dim=0) - weight[0].float()).expand(token_count, -1).contiguous()
    grad_output = torch.tensor(0.75, device=npu_device, dtype=torch.float32)
    loss = chunk_loss_cce_fused(
        hidden,
        weight.to(npu_device),
        labels,
        vt=vocab_size,
        store_logits=store_logits,
        enable_dynamic_weight_grad_tiling=dynamic,
    )
    loss.backward(grad_output)
    actual = hidden.grad.cpu()

    old_order = (unscaled.to(npu_device).to(hidden.dtype) * grad_output).to(hidden.dtype).cpu()
    new_order = (unscaled * grad_output.cpu()).to(hidden.dtype)
    assert not torch.equal(old_order, new_order)
    torch.testing.assert_close(actual, new_order if dynamic else old_order, rtol=0, atol=0)
    # Magnitudes lie in [2^-9, 2^-8), where adjacent BF16 values differ by 2^(-9-7).
    torch.testing.assert_close(new_order.float(), old_order.float(), rtol=0, atol=2**-16)
