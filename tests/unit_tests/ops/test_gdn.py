# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
from importlib import import_module
from importlib.util import find_spec, module_from_spec
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.chunk_gated_delta_rule import chunk_gated_delta_rule
from fsdp_turbo.ops.fused_recurrent_gated_delta_rule import fused_recurrent_gated_delta_rule
from fsdp_turbo.ops.fused_recurrent_gated_delta_rule.fused_recurrent_gated_delta_rule_eager import (
    fused_recurrent_gated_delta_rule_eager,
)
from fsdp_turbo.ops.registry import get_op

gdn_module = import_module("fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule")


@pytest.fixture(autouse=True)
def isolate_backend_state(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def test_chunk_gdn_config_and_lookup_use_original_operator_name(monkeypatch):
    backend = Mock()
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_gated_delta_rule"]["eager"], "*", backend)
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "eager"})
    tensor = torch.zeros(1)
    assert get_op("chunk_gated_delta_rule")(tensor, tensor, tensor, tensor, tensor) is backend.return_value
    backend.assert_called_once()


def test_chunk_gdn_missing_ascendc_dependency(monkeypatch):
    implementations = registry._BACKEND_REGISTRY["chunk_gated_delta_rule"]
    monkeypatch.setattr(registry, "_BACKEND_IMPORT_ERRORS", {})
    monkeypatch.delitem(implementations, "ascendc", raising=False)
    monkeypatch.delattr(sys.modules[gdn_module.__package__], "chunk_gated_delta_rule")
    monkeypatch.delitem(sys.modules, gdn_module.__name__)
    monkeypatch.delitem(sys.modules, f"{gdn_module.__name__}_ascendc", raising=False)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", None)
    interface = import_module(gdn_module.__name__)
    query = Mock(spec=torch.Tensor)
    query.device.type = "npu"
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "ascendc"})
    with pytest.raises(RuntimeError, match="ascendc") as caught:
        interface.chunk_gated_delta_rule(query, query, query, query, query)
    assert caught.value.__cause__.name == "fla_npu.ops.ascendc"
    backend = Mock()
    monkeypatch.setitem(implementations, "ascendc", {})
    registry.register_op("chunk_gated_delta_rule", "ascendc", devices=("npu",))(backend)
    assert ("chunk_gated_delta_rule", "ascendc") not in registry._BACKEND_IMPORT_ERRORS
    result = interface.chunk_gated_delta_rule(query, query, query, query, query)
    assert result is backend.return_value
    tensor = torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16)
    gates = torch.zeros(1, 1, 1)
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "eager"})
    output, _ = interface.chunk_gated_delta_rule(tensor, tensor, tensor, gates, gates)
    torch.testing.assert_close(output, tensor)


@pytest.mark.parametrize(
    ("device", "missing_ascendc", "expected"),
    [("cpu", False, "eager"), ("cuda", False, "triton"), ("npu", False, "ascendc"), ("npu", True, "triton")],
)
def test_chunk_gdn_auto_selects_registered_backend(monkeypatch, device, missing_ascendc, expected):
    implementations = registry._BACKEND_REGISTRY["chunk_gated_delta_rule"]
    if missing_ascendc:
        monkeypatch.delitem(implementations, "ascendc", raising=False)
    elif "ascendc" not in implementations:
        monkeypatch.setitem(implementations, "ascendc", {"npu": Mock()})
    backends = {}
    for name, devices in implementations.items():
        backend = Mock()
        backends[name] = backend
        for key in devices:
            monkeypatch.setitem(devices, key, backend)
    query = Mock(spec=torch.Tensor)
    query.device.type = device
    output = chunk_gated_delta_rule(query, query, query, query, query, scale=0.25, output_final_state=True)
    assert output is backends[expected].return_value
    assert backends[expected].call_args.kwargs["scale"] == 0.25
    assert "chunk_gated_delta_rule" not in registry._OPERATOR_REGISTRY


def test_chunk_gdn_explicit_ascendc_requires_npu():
    tensor = torch.zeros(1)
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "ascendc"})
    with pytest.raises(RuntimeError, match="ascendc"):
        chunk_gated_delta_rule(tensor, tensor, tensor, tensor, tensor)


@pytest.mark.parametrize("selected", ["ascendc", "triton", "eager", "tilelang"])
def test_chunk_gdn_configured_backend_uses_registry(monkeypatch, selected):
    backend = Mock()
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_gated_delta_rule"], selected, {"npu": backend})
    registry.set_ops_backend_config({"chunk_gated_delta_rule": selected})
    tensor = Mock(spec=torch.Tensor)
    tensor.device.type = "npu"
    output = chunk_gated_delta_rule(tensor, tensor, tensor, tensor, tensor, scale=0.25)
    assert output is backend.return_value
    assert backend.call_args.kwargs["scale"] == 0.25


def test_chunk_gdn_missing_triton_export_obeys_fallback_policy(monkeypatch):
    module_name = "fla.ops.gated_delta_rule"
    monkeypatch.setitem(sys.modules, module_name, ModuleType(module_name))
    eager = Mock()
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_gated_delta_rule"]["eager"], "*", eager)
    query = Mock(spec=torch.Tensor)
    query.device.type = "cuda"

    registry.set_ops_backend_config({"chunk_gated_delta_rule": "triton"})
    with pytest.raises(RuntimeError, match="chunk_gated_delta_rule") as caught:
        chunk_gated_delta_rule(query, query, query, query, query)
    assert isinstance(caught.value.__cause__.__cause__, ImportError)
    eager.assert_not_called()
    registry.set_ops_backend_config(
        {"chunk_gated_delta_rule": "triton", "config": {"enable_fallback": ["chunk_gated_delta_rule"]}}
    )
    assert chunk_gated_delta_rule(query, query, query, query, query) is eager.return_value


def test_chunk_gdn_triton_kernel_import_error_propagates(monkeypatch):
    module_name = "fla.ops.gated_delta_rule"
    module = ModuleType(module_name)
    error = ImportError("FLA execution failed")
    module.chunk_gated_delta_rule = Mock(side_effect=error)
    monkeypatch.setitem(sys.modules, module_name, module)
    tensor = Mock(spec=torch.Tensor)
    tensor.device.type = "cuda"
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "triton"})
    with pytest.raises(ImportError) as caught:
        chunk_gated_delta_rule(tensor, tensor, tensor, tensor, tensor)
    assert caught.value is error


def _kv_allgather_config(**ops):
    from fsdp_turbo.fsdp_turbo_config import CPPlanConfig, DistributedConfig, FSDPTurboConfig

    plan = CPPlanConfig(ulysses_function_patches=[{"target_functions": ["a.b.D.forward"], "type": "gated_delta_net"}])
    return FSDPTurboConfig(distributed=DistributedConfig(kv_allgather_parallel_size=2, cp_plan=plan), ops=ops)


@pytest.mark.parametrize("backend", ["eager", "ascendc"])
def test_chunk_gdn_cp_rejects_incompatible_backends(backend):
    with pytest.raises(ValueError, match="chunk_gated_delta_rule"):
        _kv_allgather_config(chunk_gated_delta_rule=backend)


def test_chunk_gdn_cp_rejects_backend_fallback():
    with pytest.raises(ValueError, match="fallback"):
        _kv_allgather_config(config={"enable_fallback": ["chunk_gated_delta_rule"]})


def test_chunk_gdn_cp_preserves_fla_context(monkeypatch):
    module_name = "fla.ops.gated_delta_rule"
    module = ModuleType(module_name)
    backend = Mock(return_value=(torch.zeros(1), None))
    module.chunk_gated_delta_rule = backend
    monkeypatch.setitem(sys.modules, module_name, module)
    config = _kv_allgather_config()
    assert config.ops.chunk_gated_delta_rule == "triton"
    assert registry.get_ops_backend_config() is None
    registry.set_ops_backend_config(config.ops)
    tensor = Mock(spec=torch.Tensor)
    tensor.device.type = "npu"
    context = object()
    output, state = chunk_gated_delta_rule(tensor, tensor, tensor, tensor, tensor, cp_context=context)
    assert output is backend.return_value[0] and state is None
    assert backend.call_args.kwargs["cp_context"] is context
    assert "head_first" not in backend.call_args.kwargs
    backend.assert_called_once()


@pytest.mark.skipif(
    "ascendc" not in registry._BACKEND_REGISTRY["chunk_gated_delta_rule"], reason="requires AscendC GDN"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_ascendc_rejects_head_first(dtype):
    from fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc import chunk_gated_delta_rule_ascendc

    qkv = torch.zeros(1, 2, 5, 8, dtype=dtype)
    gates = torch.zeros(qkv.shape[:-1])
    with pytest.raises(NotImplementedError, match="head_first=True"):
        chunk_gated_delta_rule_ascendc(qkv, qkv, qkv, gates, gates, head_first=True)


def test_chunk_gdn_rejects_unsupported_norm_modes():
    inputs = (torch.empty(1),) * 5
    with pytest.raises(ValueError, match="L2Norm mode"):
        chunk_gated_delta_rule(*inputs, qk_l2norm_mode="unknown")
    with pytest.raises(ValueError, match="KV-AllGather"):
        chunk_gated_delta_rule(*inputs, qk_l2norm_mode="external", cp_context=object())


@pytest.mark.parametrize(
    ("backend", "fallback"), [(None, False), ("eager", False), ("triton", False), ("ascendc", True)]
)
def test_external_norm_requires_strict_ascendc(backend, fallback):
    registry.set_ops_backend_config(
        {
            "chunk_gated_delta_rule": backend,
            "config": {"enable_fallback": ["chunk_gated_delta_rule"] if fallback else []},
        }
    )
    with pytest.raises(ValueError, match="ops.chunk_gated_delta_rule"):
        chunk_gated_delta_rule(*((torch.empty(1),) * 5), qk_l2norm_mode="external")


def test_external_norm_keeps_registry_dispatch(monkeypatch):
    backend = Mock()
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_gated_delta_rule"], "ascendc", {"npu": backend})
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "ascendc"})
    query = Mock(spec=torch.Tensor)
    query.device.type = "npu"
    for mode in ("fused", "external", "fused"):
        chunk_gated_delta_rule(*((query,) * 5), use_qk_l2norm_in_kernel=True, qk_l2norm_mode=mode)
        assert backend.call_args.kwargs.get("external_qk_l2norm", False) == (mode == "external")


def test_ascendc_external_norm_autograd_on_cpu(monkeypatch):
    def identity(function):
        return function

    guards = SimpleNamespace(autocast_custom_fwd=identity, autocast_custom_bwd=identity, input_guard=identity)
    kernels = SimpleNamespace(chunk_gated_delta_rule_fwd=Mock(), chunk_gated_delta_rule_bwd=Mock())
    spec = find_spec(f"{gdn_module.__name__}_ascendc")
    backend = module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "fla_npu.ops.ascendc", kernels)
        imports.setitem(sys.modules, "mindspeed_ops.api.triton.utils", guards)
        imports.setattr(registry, "register_op", Mock(return_value=identity))
        imports.setattr(torch.compiler, "disable", identity)
        imports.setattr(torch.library, "custom_op", Mock(return_value=identity))
        spec.loader.exec_module(backend)

    query, key, value = [torch.full((1, 4, 1, 2), fill, dtype=torch.bfloat16, requires_grad=True) for fill in (1, 2, 3)]
    gate = torch.zeros(1, 4, 1, requires_grad=True)
    beta = torch.ones_like(gate, dtype=value.dtype, requires_grad=True)
    inputs = (query, key, value, gate, beta)
    query_hat, key_hat = query.detach() + 10, key.detach() + 10
    query_inv, key_inv = torch.full_like(gate, 4), torch.full_like(gate, 5)
    norm = SimpleNamespace(
        l2norm_fwd=Mock(side_effect=[(query_hat, query_inv), (key_hat, key_inv)]),
        l2norm_bwd=Mock(side_effect=lambda normalized, inverse, grad: grad * inverse.unsqueeze(-1)),
    )
    monkeypatch.setitem(sys.modules, "mindspeed_ops.api.triton.l2norm", norm)
    forward, backward = kernels.chunk_gated_delta_rule_fwd, kernels.chunk_gated_delta_rule_bwd
    forward.return_value = (value.detach().clone(), None, gate.detach(), torch.zeros_like(gate)) + (None,) * 6
    kernel_grads = tuple(tensor.detach() for tensor in (query, key, value, beta, gate))
    backward.return_value = (*kernel_grads, None, None, None)

    output, state = backend.chunk_gated_delta_rule_ascendc(
        *inputs, use_qk_l2norm_in_kernel=True, external_qk_l2norm=True
    )
    assert state is None
    assert len(output.grad_fn.saved_tensors) == 8
    gradients = torch.autograd.grad(output, inputs, torch.ones_like(output))
    for kernel in (forward, backward):
        kernel.assert_called_once()
        torch.testing.assert_close(kernel.call_args.args[:2], (query_hat, key_hat))
        assert kernel.call_args.kwargs["use_qk_l2norm_in_kernel"] is False
    assert backward.call_args.kwargs["q_rstd"] is None
    assert backward.call_args.kwargs["k_rstd"] is None
    assert norm.l2norm_fwd.call_count == norm.l2norm_bwd.call_count == 2
    torch.testing.assert_close([call.args[0] for call in norm.l2norm_fwd.call_args_list], [query, key])
    torch.testing.assert_close(norm.l2norm_bwd.call_args_list[0].args, (query_hat, query_inv, query))
    torch.testing.assert_close(norm.l2norm_bwd.call_args_list[1].args, (key_hat, key_inv, key))
    torch.testing.assert_close(gradients, (query * 4, key * 5, value, gate, beta))


@pytest.mark.parametrize(("key_heads", "value_heads"), [(32, 32), (16, 32), (8, 24), (8, 32)])
def test_ascendc_normalization_tensors_use_saved_tensor_hooks(key_heads, value_heads):
    if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != "npu":
        pytest.skip("requires an NPU with the AscendC GDN kernel")
    pytest.importorskip("fla_npu")
    pytest.importorskip("mindspeed_ops")
    device = torch.accelerator.current_accelerator()
    shape = (1, 128, value_heads, 128)
    qk_shape = (*shape[:2], key_heads, shape[3])
    inputs = [
        torch.randn(size, device=device, dtype=torch.bfloat16).requires_grad_() for size in (qk_shape, qk_shape, shape)
    ]
    inputs.extend(
        [
            (-torch.rand(shape[:-1], device=device)).requires_grad_(),
            torch.rand(shape[:-1], device=device, dtype=torch.bfloat16).requires_grad_(),
        ]
    )
    registry.set_ops_backend_config({"chunk_gated_delta_rule": "ascendc"})
    options = dict(use_qk_l2norm_in_kernel=True)
    repeats = shape[2] // key_heads
    query, key = (states.repeat_interleave(repeats, dim=2) for states in inputs[:2]) if repeats > 1 else inputs[:2]
    reference, _ = chunk_gated_delta_rule(query, key, *inputs[2:], **options)
    upstream = torch.randn_like(reference)
    reference_grads = torch.autograd.grad(reference, inputs, upstream)
    packed = []
    restored = []

    def pack(tensor):
        packed.append(tensor.shape)
        return tensor.detach().cpu()

    def unpack(tensor):
        restored.append(tensor.shape)
        return tensor.to(device)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        actual, _ = chunk_gated_delta_rule(*inputs, **options)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    assert len(packed) == 10
    assert packed[-2:] == [qk_shape, qk_shape]
    assert restored == packed
    torch.testing.assert_close(actual, reference)
    for index, (result, expected) in enumerate(zip(actual_grads, reference_grads)):
        if repeats > 1 and index < 2:
            error = (result.float() - expected.float()).norm()
            assert error <= 0.01 * expected.float().norm()
        else:
            torch.testing.assert_close(result, expected)


@pytest.mark.parametrize('device_type', ['npu', 'cuda'])
def test_chunk_gdn_dispatches_head_first_option(monkeypatch, device_type):
    dispatch = Mock(return_value=(torch.zeros(1), None))
    monkeypatch.setattr(gdn_module, 'dispatch_op', dispatch)
    tensor = SimpleNamespace(device=SimpleNamespace(type=device_type))

    chunk_gated_delta_rule(tensor, tensor, tensor, tensor, tensor, head_first=False)

    assert dispatch.call_args.kwargs['head_first'] is False


@pytest.mark.parametrize('length', [1, 17, 65])
@pytest.mark.parametrize('normalize', [False, True])
def test_chunk_matches_recurrence_with_state_gradients(length, normalize):
    torch.manual_seed(42)
    query = torch.randn(2, length, 2, 8) * 0.2
    key = torch.randn_like(query) * 0.2
    value = torch.randn(2, length, 2, 5)
    gates = -torch.rand(2, length, 2)
    beta = torch.rand_like(gates)
    initial_state = torch.randn(2, 2, 8, 5) * 0.1
    inputs = [tensor.requires_grad_() for tensor in (query, key, value, gates, beta, initial_state)]
    options = dict(
        initial_state=initial_state,
        output_final_state=True,
        scale=0.3,
        use_qk_l2norm_in_kernel=normalize,
    )
    chunk_output, chunk_state = chunk_gated_delta_rule(*inputs[:5], **options)
    recurrent_output, recurrent_state = fused_recurrent_gated_delta_rule(*inputs[:5], **options)
    torch.testing.assert_close(chunk_output, recurrent_output, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(chunk_state, recurrent_state, atol=1e-6, rtol=1e-4)
    chunk_grads = torch.autograd.grad(chunk_output.square().sum() + chunk_state.square().sum(), inputs)
    recurrent_grads = torch.autograd.grad(recurrent_output.square().sum() + recurrent_state.square().sum(), inputs)
    for actual, expected in zip(chunk_grads, recurrent_grads):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)


def test_packed_sequences_reset_state_and_support_head_first():
    torch.manual_seed(42)
    query, key, value = [torch.randn(1, 83, 2, 8) for _ in range(3)]
    gates, beta = -torch.rand(1, 83, 2), torch.rand(1, 83, 2)
    initial_state = torch.randn(2, 2, 8, 8)
    inputs = (query, key, value, gates, beta)
    options = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    output, state = chunk_gated_delta_rule(
        *inputs, initial_state=initial_state, cu_seqlens=torch.tensor([0, 17, 83]), **options
    )
    for index, (start, end) in enumerate([(0, 17), (17, 83)]):
        expected, expected_state = fused_recurrent_gated_delta_rule(
            *(tensor[:, start:end] for tensor in inputs), initial_state=initial_state[index : index + 1], **options
        )
        torch.testing.assert_close(output[:, start:end], expected, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(state[index : index + 1], expected_state, atol=1e-6, rtol=1e-4)
    head_first, _ = chunk_gated_delta_rule(
        *(tensor.transpose(1, 2) for tensor in inputs),
        initial_state=initial_state,
        cu_seqlens=torch.tensor([0, 17, 83]),
        head_first=True,
        **options,
    )
    torch.testing.assert_close(head_first, output.transpose(1, 2))


@pytest.mark.parametrize('head_first', [False, True])
@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('output_final_state', [False, True])
def test_recurrent_cpu_layout_and_packed_state(head_first, packed, output_final_state):
    torch.manual_seed(7)
    query, key, value = [torch.randn(1, 7, 2, 4) * 0.2 for _ in range(3)]
    gates, beta = -torch.rand(1, 7, 2), torch.rand(1, 7, 2)
    initial_state = torch.randn(2 if packed else 1, 2, 4, 4) * 0.1
    inputs = [tensor.requires_grad_() for tensor in (query, key, value, gates, beta, initial_state)]
    options = dict(scale=0.4, output_final_state=output_final_state, use_qk_l2norm_in_kernel=True)
    layout_inputs = [tensor.transpose(1, 2) if head_first else tensor for tensor in inputs[:5]]
    output, state = fused_recurrent_gated_delta_rule_eager(
        *layout_inputs,
        initial_state=initial_state,
        head_first=head_first,
        cu_seqlens=torch.tensor([0, 3, 7]) if packed else None,
        **options,
    )
    sequences = [(0, 3), (3, 7)] if packed else [(0, 7)]
    reference = [
        fused_recurrent_gated_delta_rule_eager(
            *(tensor[:, start:end] for tensor in inputs[:5]),
            initial_state=initial_state[index : index + 1],
            **options,
        )
        for index, (start, end) in enumerate(sequences)
    ]
    expected = torch.cat([result[0] for result in reference], dim=1)
    actual = output.transpose(1, 2) if head_first else output
    torch.testing.assert_close(actual, expected)
    loss, expected_loss = actual.square().sum(), expected.square().sum()
    if output_final_state:
        expected_state = torch.cat([result[1] for result in reference], dim=0)
        torch.testing.assert_close(state, expected_state)
        loss = loss + state.square().sum()
        expected_loss = expected_loss + expected_state.square().sum()
    else:
        assert state is None
    actual_grads = torch.autograd.grad(loss, inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected_loss, inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_recurrent_cpu_packed_requires_single_batch():
    inputs = [torch.randn(2, 3, 1, 4) for _ in range(3)]
    gates, beta = torch.randn(2, 3, 1), torch.rand(2, 3, 1)
    with pytest.raises(ValueError, match='batch size one'):
        fused_recurrent_gated_delta_rule_eager(*inputs, gates, beta, cu_seqlens=torch.tensor([0, 3]))


def test_recurrent_cpu_packed_without_initial_state_matches_chunk():
    torch.manual_seed(11)
    query, key, value = [torch.randn(1, 7, 2, 4) * 0.2 for _ in range(3)]
    gates, beta = -torch.rand(1, 7, 2), torch.rand(1, 7, 2)
    options = dict(cu_seqlens=torch.tensor([0, 3, 7]), output_final_state=True)
    actual, actual_state = fused_recurrent_gated_delta_rule_eager(query, key, value, gates, beta, **options)
    expected, expected_state = chunk_gated_delta_rule(query, key, value, gates, beta, **options)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize(
    ("backend", "fallback", "value_heads", "decode", "expected_qk_heads"),
    [
        (None, False, 4, False, 4),
        ("ascendc", False, 4, False, 2),
        ("ascendc", False, 10, False, 10),
        ("ascendc", False, 4, True, 4),
        ("ascendc", True, 4, False, 4),
        ("eager", False, 4, False, 4),
        ("triton", False, 4, False, 4),
    ],
)
def test_qwen35_moe_gdn_head_routing(monkeypatch, backend, fallback, value_heads, decode, expected_qk_heads):
    model = import_module("fsdp_turbo.models.qwen.qwen3_5_moe.modeling_qwen3_5_moe")
    config = model.Qwen3_5MoeTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        gdn_implementation="eager" if backend == "ascendc" else "ascendc",
        **({"gdn_qk_l2norm_mode": "external"} if backend == "ascendc" and not fallback else {}),
    )
    registry.set_ops_backend_config(
        {
            "chunk_gated_delta_rule": backend,
            "config": {"enable_fallback": ["chunk_gated_delta_rule"] if fallback else []},
        }
    )
    layer = model.Qwen3_5MoeGatedDeltaNet(config, 0).to(torch.bfloat16)
    kernel = Mock(side_effect=lambda query, key, value, *args, **kwargs: (value, None))
    monkeypatch.setattr(model, "fused_recurrent_gated_delta_rule" if decode else "chunk_gated_delta_rule", kernel)
    monkeypatch.setattr(
        model, "causal_conv1d_update" if decode else "causal_conv1d", lambda states, *args, **kwargs: (states, None)
    )
    cache = None
    if decode:
        cache = Mock(layers=[Mock(record_past=False, conv_states=[None], recurrent_states=[None])])
        cache.has_previous_state.return_value = True
    layer(torch.randn(1, 1 if decode else 3, 16, dtype=torch.bfloat16), cache_params=cache)
    kernel.assert_called_once()
    query, key, value = kernel.call_args.args[:3]
    if decode:
        assert "qk_l2norm_mode" not in kernel.call_args.kwargs
    else:
        expected_mode = "external" if backend == "ascendc" and not fallback else "fused"
        assert kernel.call_args.kwargs["qk_l2norm_mode"] == expected_mode
    assert (query.size(2), key.size(2), value.size(2)) == (expected_qk_heads, expected_qk_heads, value_heads)


@pytest.mark.parametrize(
    ("batch_size", "sequence_length", "key_heads", "value_heads"),
    [
        (1, 128, 32, 32),
        (1, 128, 16, 32),
        (1, 128, 8, 24),
        (1, 128, 8, 32),
        (2, 127, 16, 32),
        (2, 127, 8, 24),
        (2, 127, 8, 32),
        (2, 129, 16, 32),
        (2, 129, 8, 24),
        (2, 129, 8, 32),
    ],
)
def test_ascendc_grouped_heads_match_explicit_expansion(batch_size, sequence_length, key_heads, value_heads):
    if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != "npu":
        pytest.skip("requires an NPU with the AscendC GDN kernel")
    pytest.importorskip("fla_npu")
    pytest.importorskip("mindspeed_ops")
    device = torch.accelerator.current_accelerator()
    shape = (batch_size, sequence_length, value_heads, 128)
    qk_shape = (*shape[:2], key_heads, shape[3])
    inputs = [
        torch.randn(size, device=device, dtype=torch.bfloat16).requires_grad_() for size in (qk_shape, qk_shape, shape)
    ]
    inputs.extend(
        [
            (-torch.rand(shape[:-1], device=device)).requires_grad_(),
            torch.rand(shape[:-1], device=device, dtype=torch.bfloat16).requires_grad_(),
        ]
    )
    from fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc import (
        chunk_gated_delta_rule_ascendc,
    )

    options = dict(use_qk_l2norm_in_kernel=True)
    repeats = shape[2] // key_heads
    query, key = (states.repeat_interleave(repeats, dim=2) for states in inputs[:2]) if repeats > 1 else inputs[:2]
    reference, _ = chunk_gated_delta_rule_ascendc(query, key, *inputs[2:], **options)
    upstream = torch.randn_like(reference)
    reference_grads = torch.autograd.grad(reference, inputs, upstream)
    actual, _ = chunk_gated_delta_rule_ascendc(*inputs, **options)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    torch.testing.assert_close(actual, reference)
    for index, (result, expected) in enumerate(zip(actual_grads, reference_grads)):
        if repeats > 1 and index < 2:
            error = (result.float() - expected.float()).norm()
            assert error <= 0.01 * expected.float().norm()
        else:
            torch.testing.assert_close(result, expected)
