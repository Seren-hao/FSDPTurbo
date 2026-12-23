"""CPU contracts and explicitly enabled NPU tests for einsum."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig
from fsdp_turbo.ops.einsum import einsum
from fsdp_turbo.ops.einsum import einsum_deepgemm
from fsdp_turbo.ops import registry


@pytest.fixture(autouse=True)
def isolate_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


class _CPUStorageWithNPUMetadata(torch.Tensor):
    """Simulate NPU routing with CPU storage; no accelerator allocation or kernel."""

    @property
    def device(self):
        return SimpleNamespace(type='npu')


@pytest.mark.parametrize('shape', [(2, 3, 2, 8), (2, 0, 2, 8)])
def test_reference_and_cpu_fallback_gradients(shape):
    """
    Author: tichang
    Date: 2026-10-21
    Description: Preserve reference outputs and gradients, including empty inputs.
    Remarks: CPU synthetic tensors with the eager backend.
    """
    registry.set_ops_backend_config({"einsum": "eager"})
    inputs = torch.randn((*shape[:-1], shape[-1] * 2), dtype=torch.float64)[..., ::2].requires_grad_()
    weight = torch.randn(2, 4, 16, dtype=torch.float64)[..., ::2].requires_grad_()
    expected = torch.einsum('bsgd,grd->bsgr', inputs, weight)
    actual = einsum("bsgd,grd->bsgr", inputs, weight)
    grad_output = torch.randn(2, shape[1], 4, 2, dtype=torch.float64).transpose(-1, -2)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, (inputs, weight), grad_output),
        torch.autograd.grad(expected, (inputs, weight), grad_output),
    ):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_invalid_equations_and_backend_config():
    """
    Author: tichang
    Date: 2026-10-21
    Description: Reject invalid dimensions, dtypes and nonstring backend configuration.
    Remarks: No accelerator or external package required.
    """
    with pytest.raises(RuntimeError):
        einsum("ij,jk->ik", torch.randn(2, 3), torch.randn(4, 2))
    with pytest.raises(RuntimeError):
        einsum("bsgd,grd->bsgr", torch.randn(1, 2, 2, 8), torch.randn(2, 4, 8, dtype=torch.float64))
    with pytest.raises(ValueError, match="ops.einsum"):
        FSDPTurboConfig(ops={"einsum": True})


def test_eager_supports_general_einsum_equations():
    registry.set_ops_backend_config({"einsum": "eager"})
    left = torch.randn(2, 3, 4, requires_grad=True)
    right = torch.randn(4, 5, requires_grad=True)
    torch.testing.assert_close(einsum("...i,ij->...j", left, right), torch.einsum("...i,ij->...j", left, right))


@pytest.fixture(name="einsum_backend")
def load_einsum_backend():
    """Use the real lazy adapter without importing the legacy NPU package."""
    loader = einsum_deepgemm._get_deepgemm
    loader.cache_clear()
    yield einsum_deepgemm
    loader.cache_clear()


def test_deepgemm_selection_supports_general_einsum(einsum_backend, monkeypatch):
    def unexpected_backend_import(name):
        pytest.fail(f"General einsum must not import an optional backend: {name}")

    monkeypatch.setattr(einsum_backend, "import_module", unexpected_backend_import)
    registry.set_ops_backend_config({"einsum": "deepgemm"})
    left = torch.randn(2, 3, 4).as_subclass(_CPUStorageWithNPUMetadata)
    right = torch.randn(4, 5).as_subclass(_CPUStorageWithNPUMetadata)
    actual = einsum("...i,ij->...j", left, right)
    expected = torch.einsum("...i,ij->...j", left, right)
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected.as_subclass(torch.Tensor))


def test_einsum_mixed_dtypes_preserve_eager_and_cached_acceleration(einsum_backend, monkeypatch):
    calls = []

    def deepgemm_einsum(expression, left, right, output):
        calls.append(left.dtype)
        output.copy_(torch.einsum(expression, left, right))

    monkeypatch.setattr(einsum_backend, "_get_deepgemm", lambda: SimpleNamespace(einsum=deepgemm_einsum))
    registry.set_ops_backend_config({"einsum": "deepgemm"})
    for current_dtype in (torch.bfloat16, torch.float32, torch.float16, torch.bfloat16):
        inputs = torch.randn(1, 3, 2, 8, dtype=current_dtype).as_subclass(_CPUStorageWithNPUMetadata)
        weight = torch.randn(2, 4, 8, dtype=current_dtype).as_subclass(_CPUStorageWithNPUMetadata)
        inputs.requires_grad_()
        weight.requires_grad_()
        output = einsum("bsgd,grd->bsgr", inputs, weight)
        expected = torch.einsum("bsgd,grd->bsgr", inputs, weight)
        torch.testing.assert_close(output.as_subclass(torch.Tensor), expected.as_subclass(torch.Tensor))
        for actual_grad, expected_grad in zip(
            torch.autograd.grad(output.sum(), (inputs, weight)),
            torch.autograd.grad(expected.sum(), (inputs, weight)),
        ):
            torch.testing.assert_close(actual_grad.as_subclass(torch.Tensor), expected_grad.as_subclass(torch.Tensor))
    assert calls == [torch.bfloat16] * 6


@pytest.mark.parametrize(
    'error',
    [
        ModuleNotFoundError('missing extension', name='deep_gemm._C'),
        ModuleNotFoundError('missing dependency', name='broken_dependency'),
        ImportError('incompatible binary'),
    ],
)
def test_unavailable_deepgemm_dependencies_preserve_cause(einsum_backend, monkeypatch, error):
    """
    Author: tichang
    Date: 2026-10-29
    Description: Keep the original import failure as the unavailable-backend exception cause.
    Remarks: CPU-only import simulation; no accelerator required.
    """

    def broken_import(name):
        raise error

    monkeypatch.setattr(einsum_backend, "import_module", broken_import)
    with pytest.raises(ModuleNotFoundError) as raised:
        einsum_backend._get_deepgemm()
    assert raised.value.__cause__ is error


@pytest.mark.parametrize('failed_expression', ['bhr,hdr->bhd', 'bhd,hdr->bhr', 'bhd,bhr->hdr'])
def test_backend_execution_errors_are_not_hidden(einsum_backend, monkeypatch, failed_expression):
    """
    Author: tichang
    Date: 2026-10-29
    Description: Propagate forward and backward errors without silently rerunning the reference.
    Remarks: Simulated NPU metadata and CPU contractions; no accelerator required.
    """

    def deepgemm_einsum(expression, left, right, output):
        if expression == failed_expression:
            raise RuntimeError('backend execution failed')
        output.copy_(torch.einsum(expression, left, right))

    def unexpected_fallback(*args):
        pytest.fail('Execution failures must not fall back')

    monkeypatch.setattr(einsum_backend, "_get_deepgemm", lambda: SimpleNamespace(einsum=deepgemm_einsum))
    monkeypatch.setattr(einsum_backend, "_eager", unexpected_fallback)
    registry.set_ops_backend_config({"einsum": "deepgemm"})
    inputs = torch.randn(1, 3, 2, 8, dtype=torch.bfloat16)
    weight = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    inputs = inputs.as_subclass(_CPUStorageWithNPUMetadata).detach().requires_grad_()
    weight = weight.as_subclass(_CPUStorageWithNPUMetadata).detach().requires_grad_()
    with pytest.raises(RuntimeError, match='backend execution failed'):
        output = einsum("bsgd,grd->bsgr", inputs, weight)
        torch.autograd.grad(output, (inputs, weight), torch.ones_like(output))


def test_mocked_backend_recompute_and_two_updates(einsum_backend, monkeypatch):
    """
    Author: tichang
    Date: 2026-10-21
    Description: Check all contractions, strided dy, saved storage and recompute.
    Remarks: Load just the backend source; substitute CPU contractions for kernels.
    """
    backend = einsum_backend
    calls = []

    def deepgemm_einsum(expression, left, right, output):
        calls.append(expression)
        output.copy_(torch.einsum(expression, left, right))

    monkeypatch.setattr(backend, "_get_deepgemm", lambda: SimpleNamespace(einsum=deepgemm_einsum))
    inputs = torch.randn(3, 2, 8, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    reference_weight = weight.detach().clone().requires_grad_()
    first_output = None
    first_value = None
    for _ in range(2):
        output = checkpoint(backend._DeepGemmEinsum.apply, inputs, weight, use_reentrant=False)
        reference = torch.einsum('bhr,hdr->bhd', inputs, reference_weight)
        grad_output = torch.randn(3, 4, 2, dtype=torch.float64).transpose(1, 2)
        if first_output is None:
            first_output, first_value = output, output.detach().clone()
        actual_grads = torch.autograd.grad(output, (inputs, weight), grad_output)
        expected_grads = torch.autograd.grad(reference, (inputs, reference_weight), grad_output)
        torch.testing.assert_close(output, reference)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)
        with torch.no_grad():
            weight.add_(actual_grads[1], alpha=-0.01)
            reference_weight.add_(expected_grads[1], alpha=-0.01)
    torch.testing.assert_close(first_output, first_value)
    assert calls.count('bhr,hdr->bhd') == 4
    assert calls.count('bhd,hdr->bhr') == calls.count('bhd,bhr->hdr') == 2


@pytest.mark.skipif(os.environ.get('RUN_NPU_TESTS') != '1', reason='requires explicit NPU execution')
def test_real_npu_three_way_projection(record_property):
    """
    Author: tichang
    Date: 2026-10-21
    Description: Compare real BF16 NPU projection and gradients to torch and FP32.
    Remarks: Run only behind an eight-card idle gate with compatible DeepGEMM.
    """
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible()
    torch.accelerator.set_device_index(0)
    torch.manual_seed(20261021)
    device = torch.accelerator.current_accelerator()
    inputs = (torch.randn(1, 128, 8, 4096, device=device) * 0.25).bfloat16().requires_grad_()
    weight = (torch.randn(8, 1024, 4096, device=device) * 0.02).bfloat16().requires_grad_()
    grad_output = (torch.randn(1, 128, 1024, 8, device=device) * 0.25).bfloat16().transpose(-1, -2)
    outputs = []
    for backend in ("eager", "deepgemm"):
        registry.set_ops_backend_config({"einsum": backend})
        outputs.append(einsum("bsgd,grd->bsgr", inputs, weight))
    gradients = [torch.autograd.grad(output, (inputs, weight), grad_output) for output in outputs]
    ref_inputs = inputs.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    reference = torch.einsum('bsgd,grd->bsgr', ref_inputs, ref_weight)
    references = [reference, *torch.autograd.grad(reference, (ref_inputs, ref_weight), grad_output.float())]
    for backend_name, output, grads in zip(['torch', 'deepgemm'], outputs, gradients):
        for direction, actual, expected in zip(['forward', 'dgrad', 'wgrad'], (output, *grads), references):
            delta = actual.float() - expected.float()
            relative_l2 = (delta.norm() / expected.float().norm().clamp_min(1e-12)).item()
            normalized_max = (delta.abs().max() / expected.float().abs().max().clamp_min(1e-12)).item()
            record_property(backend_name + '_' + direction + '_relative_l2', relative_l2)
            record_property(backend_name + '_' + direction + '_normalized_max', normalized_max)
            assert torch.isfinite(actual).all()
            assert relative_l2 <= 0.01
            assert normalized_max <= 0.03
