# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""End-to-end guards for ``AllToAllGroupedMatmul`` backward gradients on NPU.

The autograd Function runs for real against the environment's torch_npu: tensors
live on ``npu``, the HCCL communicator name comes from a real single-rank process
group, and the weight gradient is produced by the real ``npu_grouped_matmul``
kernel.  Only the two alltoallv communication kernels are substituted — their
``ep_world_size`` argument accepts 8/16/32/64 ranks only (torch_npu op docs),
which a single-process unit test cannot provide.

The stand-ins compute the math those kernels perform under identity routing (each
rank keeps its own tokens), so the op degenerates into grouped linear layers and
the gradients landing on ``inputs`` / ``weights`` / ``shared_inputs`` /
``shared_weight`` must equal the analytic gradients ``dx = dy @ W`` and
``dW = dy.T @ x``.

This pins the backward fix — ``npu_grouped_matmul`` must receive
``([output_grad.T], [permute_output])`` and ``npu_gmm_alltoallv`` must not carry
the stale ``trans_gmm_weight`` flag.  Reverting either changes which tensors get
multiplied; with ``K != N`` the shapes no longer compose, so the regression fails
loudly instead of producing silently wrong gradients.
"""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from fsdp_turbo.utils.device import get_accelerator_name, set_accelerator_compatible

mc2_module = pytest.importorskip("fsdp_turbo.ops.all2all_grouped_matmul.all2all_grouped_matmul_ascendc")
combine_module = pytest.importorskip("fsdp_turbo.ops.grouped_matmul_all2all.grouped_matmul_all2all_ascendc")
torch_npu = mc2_module.torch_npu
try:
    device = torch.device(get_accelerator_name())
except RuntimeError as error:
    pytest.skip(str(error), allow_module_level=True)
if device.type != "npu":
    pytest.skip("requires an NPU device", allow_module_level=True)

E, K, N = 2, 128, 256  # experts, hidden-in, hidden-out; K != N so wrong operand orders break shapes
COUNTS = [32, 16]  # per-expert token counts, 16-aligned for the real GMM kernel
T = sum(COUNTS)


def _rows(tensor, counts):
    """Split ``tensor`` along dim 0 into chunks sized by ``counts``."""
    return list(torch.split(tensor, counts, dim=0))


def _npu_alltoallv_gmm_identity(
    inputs, weights, hcomm, ep_world_size, send_counts, recv_counts, mm_x=None, mm_weight=None, **kwargs
):
    """Grouped linear under identity routing: ``y_e = x_e @ W_e.T``."""
    weights = weights.transpose(-1, -2) if kwargs.get("trans_gmm_weight") else weights
    output = torch.cat([x @ w for x, w in zip(_rows(inputs, recv_counts), weights)])
    shared_output = None if mm_x is None else mm_x @ (mm_weight.t() if kwargs.get("trans_mm_weight") else mm_weight)
    return output, shared_output, inputs if kwargs["permute_out_flag"] else None


def _npu_gmm_alltoallv_identity(
    output_grad, weights, hcomm, ep_world_size, recv_counts, send_counts, mm_x=None, mm_weight=None, **kwargs
):
    """Reverse of the forward stand-in: ``dx_e = dy_e @ W_e``.

    ``trans_gmm_weight`` is honoured on purpose: the production backward must not
    pass it, and a stale flag transposes ``W_e`` to ``[K, N]`` so the shapes stop
    composing instead of producing silently wrong gradients.
    """
    weights = weights.transpose(-1, -2) if kwargs.get("trans_gmm_weight") else weights
    inputs_grad = torch.cat([dy @ w for dy, w in zip(_rows(output_grad, recv_counts), weights)])
    shared_inputs_grad = (
        None if mm_x is None else mm_x @ (mm_weight.t() if kwargs.get("trans_mm_weight") else mm_weight)
    )
    return inputs_grad, shared_inputs_grad


@contextmanager
def _single_rank_hccl_group():
    """Real single-rank HCCL group, so production computes a real communicator name."""
    set_accelerator_compatible(torch.get_device_module(device))
    torch.accelerator.set_device_index(0)
    dist.init_process_group(backend="hccl", init_method="tcp://127.0.0.1:29531", rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _patch_comm_kernels(monkeypatch):
    # Substitute only the two kernels that need 8+ ranks; npu_grouped_matmul and
    # everything else on the real torch_npu module stays untouched.
    monkeypatch.setattr(torch_npu, "npu_alltoallv_gmm", _npu_alltoallv_gmm_identity)
    monkeypatch.setattr(torch_npu, "npu_gmm_alltoallv", _npu_gmm_alltoallv_identity)


def test_expert_backward_matches_analytic_gradients(monkeypatch):
    """Without a shared expert the backward must produce exactly the gradients of
    ``x_e @ W_e.T``: ``dx = dy @ W`` and ``dW = dy.T @ x`` from the real kernel.
    """
    torch.manual_seed(0)
    inputs = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(E, N, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    output_mask = torch.randn(T, N, device=device, dtype=torch.bfloat16)

    _patch_comm_kernels(monkeypatch)
    with _single_rank_hccl_group() as group:
        output, shared_output = mc2_module.AllToAllGroupedMatmul.apply(
            inputs, weights, group, COUNTS, COUNTS, None, None
        )

        assert shared_output is None
        (output * output_mask).sum().backward()

    # The real kernel and plain matmul round bf16 differently, so compare in fp32.
    expected_dx = torch.cat([m @ w for m, w in zip(_rows(output_mask, COUNTS), weights)])
    expected_dw = torch.stack([m.t() @ x for m, x in zip(_rows(output_mask, COUNTS), _rows(inputs, COUNTS))])
    assert torch.allclose(inputs.grad.float(), expected_dx.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(weights.grad.float(), expected_dw.float(), rtol=2e-2, atol=2e-2)


def test_shared_expert_backward_matches_analytic_gradients(monkeypatch):
    """With a shared expert the shared path must additionally produce the
    gradients of ``shared_inputs @ shared_weight.T`` on both operands.
    """
    torch.manual_seed(0)
    inputs = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(E, N, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    shared_inputs = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    shared_weight = torch.randn(N, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    output_mask = torch.randn(T, N, device=device, dtype=torch.bfloat16)
    shared_mask = torch.randn(T, N, device=device, dtype=torch.bfloat16)

    _patch_comm_kernels(monkeypatch)
    with _single_rank_hccl_group() as group:
        output, shared_output = mc2_module.AllToAllGroupedMatmul.apply(
            inputs, weights, group, COUNTS, COUNTS, shared_inputs, shared_weight
        )

        ((output * output_mask).sum() + (shared_output * shared_mask).sum()).backward()

    expected_dx = torch.cat([m @ w for m, w in zip(_rows(output_mask, COUNTS), weights)])
    expected_dw = torch.stack([m.t() @ x for m, x in zip(_rows(output_mask, COUNTS), _rows(inputs, COUNTS))])
    expected_shared_dx = (shared_mask @ shared_weight).float()
    expected_shared_dw = (shared_mask.t() @ shared_inputs).float()
    assert torch.allclose(inputs.grad.float(), expected_dx.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(weights.grad.float(), expected_dw.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(shared_inputs.grad.float(), expected_shared_dx, rtol=2e-2, atol=2e-2)
    assert torch.allclose(shared_weight.grad.float(), expected_shared_dw, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("function", [mc2_module.AllToAllGroupedMatmul, combine_module.GroupedMatmulAllToAll])
@pytest.mark.parametrize("need_input,need_weight", [(True, False), (False, True)])
@pytest.mark.parametrize("need_shared_input,need_shared_weight", [(True, False), (False, True)])
def test_frozen_experts_skip_gradients(
    monkeypatch, function, need_input, need_weight, need_shared_input, need_shared_weight
):
    torch.manual_seed(7)
    inputs = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=need_input)
    weights = torch.randn(E, N, K, device=device, dtype=torch.bfloat16, requires_grad=need_weight)
    shared_inputs = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=need_shared_input)
    shared_weight = torch.randn(N, K, device=device, dtype=torch.bfloat16, requires_grad=need_shared_weight)
    output_mask = torch.randn(T, N, device=device, dtype=torch.bfloat16)
    shared_mask = torch.randn_like(output_mask)

    dispatch = Mock(side_effect=_npu_alltoallv_gmm_identity)
    combine = Mock(side_effect=_npu_gmm_alltoallv_identity)
    wgrad = Mock(wraps=torch_npu.npu_grouped_matmul)
    monkeypatch.setattr(torch_npu, "npu_alltoallv_gmm", dispatch)
    monkeypatch.setattr(torch_npu, "npu_gmm_alltoallv", combine)
    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", wgrad)
    with _single_rank_hccl_group() as group:
        output, shared_output = function.apply(inputs, weights, group, COUNTS, COUNTS, shared_inputs, shared_weight)
        ((output * output_mask).sum() + (shared_output * shared_mask).sum()).backward()

    inverse = combine if function is mc2_module.AllToAllGroupedMatmul else dispatch
    assert inverse.call_count == int(need_input or (function is combine_module.GroupedMatmulAllToAll and need_weight))
    if dispatch.called:
        assert dispatch.call_args.kwargs["permute_out_flag"] == need_weight
    assert wgrad.call_count == int(need_weight)
    expected = torch.cat([chunk @ weight.t() for chunk, weight in zip(_rows(inputs, COUNTS), weights)])
    expected_shared = shared_inputs @ shared_weight.t()
    trainable = [tensor for tensor in (inputs, weights, shared_inputs, shared_weight) if tensor.requires_grad]
    gradients = torch.autograd.grad((expected * output_mask).sum() + (expected_shared * shared_mask).sum(), trainable)
    for tensor, grad in zip(trainable, gradients):
        torch.testing.assert_close(tensor.grad, grad, rtol=2e-2, atol=2e-2)
