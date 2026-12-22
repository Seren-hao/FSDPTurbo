"""Chunk loss preserves gradient dtype and matches the unchunked loss."""

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.memory.chunk_loss.chunk_loss import ChunkLoss, calculate_lm_loss, chunk_loss


@pytest.mark.parametrize(
    ("budget_mb", "rows"),
    [
        (None, [11]),
        (48 / 2**20, [3, 3, 3, 2]),
        (1 / 2**20, [1] * 11),
        (1.0, [11]),
    ],
)
def test_optional_weight_grad_budget(monkeypatch, budget_mb, rows):
    torch.manual_seed(7)
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(11, 4, requires_grad=True)
    targets = torch.randint(11, (1, 7))
    expected = F.cross_entropy(F.linear(hidden, weight).flatten(0, 1), targets.flatten())
    expected_grads = torch.autograd.grad(expected, (hidden, weight))
    arguments = [dict(shift_labels=targets, alpha=torch.tensor(targets.numel()), reduction="sum")]
    observed = []
    addmm = torch.Tensor.addmm_

    def record_tile(target, left, right):
        observed.append(target.size(0))
        return addmm(target, left, right)

    monkeypatch.setattr(torch.Tensor, "addmm_", record_tile)
    options = {} if budget_mb is None else {"weight_grad_tile_mb": budget_mb}
    actual = chunk_loss(hidden, weight, None, calculate_lm_loss, arguments, 3, **options)
    assert observed == rows * 3
    torch.testing.assert_close(actual, expected)
    for result, reference in zip(torch.autograd.grad(actual, (hidden, weight)), expected_grads):
        torch.testing.assert_close(result, reference)


@pytest.mark.parametrize("budget_mb", [0, -1, float("nan"), float("inf"), True])
def test_invalid_weight_grad_budget(budget_mb):
    arguments = [dict(shift_labels=torch.zeros(1, 1, dtype=torch.long), alpha=torch.tensor(1), reduction="sum")]
    with pytest.raises(ValueError, match="weight_grad_tile_mb"):
        chunk_loss(
            torch.zeros(1, 1, 2), torch.ones(3, 2), None, calculate_lm_loss, arguments, 1, weight_grad_tile_mb=budget_mb
        )


@pytest.mark.parametrize("custom_callback", [False, True])
def test_budget_reuses_autocast_projection_weight(monkeypatch, custom_callback):
    torch.manual_seed(7)
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(11, 4, requires_grad=True)
    targets = torch.randint(11, (1, 7))
    operands = []
    matmul = torch.Tensor.matmul

    def record_matmul(left, right):
        operands.append(right)
        return matmul(left, right)

    def callback(inputs, head, bias, **kwargs):
        assert head is weight
        return calculate_lm_loss(inputs, head, bias, **kwargs)

    monkeypatch.setattr(torch.Tensor, "matmul", record_matmul)
    arguments = [dict(shift_labels=targets, alpha=torch.tensor(targets.numel()), reduction="sum")]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = F.cross_entropy(F.linear(hidden, weight).float().flatten(0, 1), targets.flatten())
        actual = chunk_loss(
            hidden,
            weight,
            None,
            callback if custom_callback else calculate_lm_loss,
            arguments,
            3,
            weight_grad_tile_mb=48 / 2**20,
        )
    assert len(operands) == 3 and all(operand is operands[0] for operand in operands)
    assert operands[0].dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected, (hidden, weight))
    for result, reference in zip(torch.autograd.grad(actual, (hidden, weight)), expected_grads):
        torch.testing.assert_close(result, reference, rtol=0.02, atol=0.002)


def test_original_six_argument_chunk_loss_function():
    hidden = torch.randn(1, 2, 4, requires_grad=True)
    weight = torch.randn(3, 4, requires_grad=True)
    arguments = [dict(shift_labels=torch.zeros(1, 2, dtype=torch.long), alpha=torch.tensor(2), reduction="sum")]
    loss = ChunkLoss.apply(hidden, weight, None, calculate_lm_loss, arguments, 2)
    loss.backward()
    assert hidden.grad is not None and weight.grad is not None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_chunk_gradients_preserve_weight_dtype(dtype):
    torch.manual_seed(7)
    hidden = torch.randn(2, 17, 4, dtype=dtype, requires_grad=True)
    weight = torch.randn(11, 4, dtype=dtype, requires_grad=True)
    chunk_hidden = hidden.detach().clone().requires_grad_()
    chunk_weight = weight.detach().clone().requires_grad_()
    targets = torch.randint(11, (2, 17))
    expected = F.cross_entropy(F.linear(hidden, weight).float().reshape(-1, 11), targets.flatten())
    arguments = [
        dict(shift_labels=labels, alpha=torch.tensor(34), reduction="sum") for labels in targets.split(4, dim=1)
    ]
    actual = chunk_loss(chunk_hidden, chunk_weight, None, calculate_lm_loss, arguments, 4)
    # Check the live backward buffer, not just the returned parameter gradient.
    saved_weight_gradient = actual.grad_fn.saved_tensors[1]
    assert saved_weight_gradient.dtype == dtype
    assert saved_weight_gradient.nbytes == chunk_weight.nbytes
    (expected / 3).backward()
    (actual / 3).backward()
    torch.testing.assert_close(actual, expected, rtol=0.0001, atol=0.0001)
    torch.testing.assert_close(chunk_weight.grad, weight.grad, rtol=0.03, atol=0.002)
    torch.testing.assert_close(chunk_hidden.grad, hidden.grad, rtol=0.01, atol=0.0001)
    assert chunk_weight.grad.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [3, 5, 64])
@pytest.mark.parametrize("alpha_layout", ["scalar", "sample", "token"])
@pytest.mark.parametrize("split_arguments", [False, True])
def test_merged_tokens_match_dense_loss_and_gradients(dtype, chunk_size, alpha_layout, split_arguments):
    torch.manual_seed(17)
    hidden = torch.randn(3, 4, 7, dtype=dtype).transpose(1, 2).requires_grad_()
    weight = torch.randn(11, 4, dtype=dtype, requires_grad=True)
    targets = torch.randint(11, (3, 7))
    targets[0, 2:5] = -100
    targets[1, -1] = -100
    valid = targets.ne(-100)
    if alpha_layout == "scalar":
        alpha = valid.sum()
        expanded_alpha = alpha
    elif alpha_layout == "sample":
        alpha = valid.sum(1) * targets.shape[0]
        expanded_alpha = alpha[:, None]
    else:
        alpha = torch.arange(1, targets.numel() + 1).reshape_as(targets).float()
        expanded_alpha = alpha
    losses = F.cross_entropy(
        F.linear(hidden, weight).float().reshape(-1, 11), targets.reshape(-1), reduction="none"
    ).reshape_as(targets)
    expected = (losses / expanded_alpha).sum()
    reduction = "sum" if alpha_layout == "scalar" else "none"
    if split_arguments:
        arguments = [
            dict(
                shift_labels=labels,
                alpha=alpha[:, start : start + chunk_size] if alpha.ndim == 2 else alpha,
                reduction=reduction,
            )
            for start, labels in zip(range(0, targets.shape[1], chunk_size), targets.split(chunk_size, dim=1))
        ]
    else:
        arguments = [dict(shift_labels=targets, alpha=alpha, reduction=reduction)]

    chunk_hidden = hidden.detach().clone().requires_grad_()
    chunk_weight = weight.detach().clone().requires_grad_()
    chunk_lengths = []

    def record_projection(hidden_chunk, head_weight, head_bias, **kwargs):
        assert hidden_chunk.shape[0] == 1
        assert hidden_chunk.shape[1] <= chunk_size
        assert kwargs["shift_labels"].shape == hidden_chunk.shape[:2]
        if alpha_layout != "scalar":
            assert kwargs["alpha"].shape == kwargs["shift_labels"].shape
        chunk_lengths.append(hidden_chunk.shape[1])
        return calculate_lm_loss(hidden_chunk, head_weight, head_bias, **kwargs)

    actual = chunk_loss(chunk_hidden, chunk_weight, None, record_projection, arguments, chunk_size)
    (expected / 3).backward()
    (actual / 3).backward()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    tolerance = dict(rtol=0.03, atol=0.002) if dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_hidden.grad, hidden.grad, **tolerance)
    torch.testing.assert_close(chunk_weight.grad, weight.grad, **tolerance)
    token_count = int(valid.sum()) if alpha_layout == "scalar" else targets.numel()
    assert chunk_lengths == [min(chunk_size, token_count - start) for start in range(0, token_count, chunk_size)]


@pytest.mark.parametrize("budget_mb", [None, 48 / 2**20])
def test_frozen_head_skips_weight_gradient(monkeypatch, budget_mb):
    torch.manual_seed(7)
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(11, 4)
    labels = torch.tensor([[1, 2, -100, 4, 5, 6, -100]])
    expected = F.cross_entropy(F.linear(hidden, weight).flatten(0, 1), labels.flatten())
    (expected_grad,) = torch.autograd.grad(expected * 2, hidden)
    arguments = [dict(shift_labels=labels, alpha=labels.ne(-100).sum(), reduction="sum")]

    def unexpected_update(*args, **kwargs):
        pytest.fail("A frozen head must not accumulate a weight gradient")

    monkeypatch.setattr(torch.Tensor, "addmm_", unexpected_update)
    actual = chunk_loss(hidden, weight, None, calculate_lm_loss, arguments, 3, weight_grad_tile_mb=budget_mb)
    assert all(tensor is None or tensor.shape != weight.shape for tensor in actual.grad_fn.saved_tensors)
    torch.testing.assert_close(actual, expected)
    (actual * 2).backward()
    torch.testing.assert_close(hidden.grad, expected_grad)
    assert weight.grad is None


@pytest.mark.parametrize("budget_mb", [None, 48 / 2**20])
@pytest.mark.parametrize("train_head", [False, True])
def test_frozen_hidden_skips_input_gradient(monkeypatch, budget_mb, train_head):
    torch.manual_seed(7)
    hidden = torch.randn(1, 7, 4)
    weight = torch.randn(11, 4, requires_grad=train_head)
    labels = torch.tensor([[1, 2, -100, 4, 5, 6, -100]])
    expected = F.cross_entropy(F.linear(hidden, weight).flatten(0, 1), labels.flatten())
    arguments = [dict(shift_labels=labels, alpha=labels.ne(-100).sum(), reduction="sum")]

    def unexpected_gradient(*args, **kwargs):
        pytest.fail("Unexpected gradient computation for frozen inputs")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "matmul", unexpected_gradient)
        if not train_head:
            guard.setattr(torch.autograd, "grad", unexpected_gradient)
        actual = chunk_loss(hidden, weight, None, calculate_lm_loss, arguments, 3, weight_grad_tile_mb=budget_mb)

    torch.testing.assert_close(actual, expected)
    assert actual.requires_grad == train_head
    if train_head:
        assert actual.grad_fn.saved_tensors[0] is None
        (actual * 2).backward()
        torch.testing.assert_close(weight.grad, torch.autograd.grad(expected * 2, weight)[0])
