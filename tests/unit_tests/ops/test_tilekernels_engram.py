"""CPU and adapter contract tests for TileKernels Engram gating."""

import pytest
import torch

from fsdp_turbo.fsdp_turbo_config import (
    DistributedConfig,
    FSDPTurboConfig,
    ModelConfig,
    load_config_from_yaml,
)


def _reference(hidden, kv, query_weight, key_weight, eps, clamp_value, token_mask=None):
    copies, hidden_size = hidden.shape[-2:]
    key, value = kv.split([copies * hidden_size, hidden_size], dim=-1)
    key = key.float().unflatten(-1, (copies, hidden_size))
    states = hidden.float()
    weight = query_weight.float() * key_weight.float()
    reciprocal = torch.rsqrt(states.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (states * weight * key).sum(-1) * reciprocal * hidden_size**-0.5
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (states + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


def _make_inputs(hidden_size=8, dtype=torch.float32):
    generator = torch.Generator().manual_seed(31)
    hidden = torch.randn(2, 3, 4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    kv = torch.randn(2, 3, 5 * hidden_size, generator=generator).to(dtype).requires_grad_(True)
    query_weight = torch.randn(4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    key_weight = torch.randn(4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    token_mask = torch.tensor([[True, False, True], [False, True, True]])
    return hidden, kv, query_weight, key_weight, token_mask


def _assert_forward_and_gradients(operator, inputs):
    hidden, kv, query_weight, key_weight, token_mask = inputs
    reference_inputs = [
        tensor.detach().clone().requires_grad_(True) for tensor in (hidden, kv, query_weight, key_weight)
    ]
    expected = _reference(*reference_inputs, 1e-6, 1e-6, token_mask)
    actual = operator(hidden, kv, query_weight, key_weight, 1e-6, 1e-6, token_mask)
    grad_output = torch.randn_like(expected)
    actual_gradients = torch.autograd.grad(actual, inputs[:4], grad_output)
    expected_gradients = torch.autograd.grad(expected, reference_inputs, grad_output)
    tolerance = 2e-2 if hidden.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=tolerance, atol=tolerance)


def test_engram_config_uses_default_backend_selection():
    config = FSDPTurboConfig()
    assert config.ops.engram_gate is None


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_engram_config_accepts_backends_from_yaml(tmp_path, implementation):
    path = tmp_path / "config.yaml"
    path.write_text(f"ops:\n  engram_gate: {implementation}\n", encoding="utf-8")
    assert load_config_from_yaml(path).ops.engram_gate == implementation


@pytest.mark.parametrize("implementation", ["unknown", "", True, 1, [], {}])
def test_engram_config_rejects_invalid_backends(implementation):
    with pytest.raises(ValueError, match="engram_gate"):
        FSDPTurboConfig(ops={"engram_gate": implementation})


def test_engram_config_accepts_null_backend():
    config = FSDPTurboConfig(ops={"engram_gate": None})
    assert config.ops.engram_gate is None


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_legacy_engram_gate_impl_rejected(tmp_path, implementation):
    path = tmp_path / "config.yaml"
    path.write_text(f"model:\n  engram_gate_impl: {implementation}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"model\.engram_gate_impl has been removed"):
        load_config_from_yaml(path)


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_native_cp_requires_eager_engram(implementation):
    model = ModelConfig()
    distributed = DistributedConfig(kv_allgather_parallel_size=2)
    ops = {"inplace_rope": "eager", "einsum": "eager", "partial_rope": "eager", "engram_gate": implementation}
    if implementation == "eager":
        FSDPTurboConfig(model=model, distributed=distributed, ops=ops)
    else:
        with pytest.raises(ValueError, match="CP requires eager Engram gating"):
            FSDPTurboConfig(model=model, distributed=distributed, ops=ops)
