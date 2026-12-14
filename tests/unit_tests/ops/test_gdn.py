# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.ops.chunk_gated_delta_rule import chunk_gated_delta_rule
from fsdp_turbo.ops.fused_recurrent_gated_delta_rule import fused_recurrent_gated_delta_rule
from fsdp_turbo.ops.fused_recurrent_gated_delta_rule.fused_recurrent_gated_delta_rule_eager import (
    fused_recurrent_gated_delta_rule_eager,
)

gdn_module = import_module("fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule")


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
    ("backend", "value_heads", "decode", "expected_qk_heads"),
    [
        ("ascendc", 4, False, 2),
        ("ascendc", 10, False, 10),
        ("ascendc", 4, True, 4),
        ("eager", 4, False, 4),
        ("auto", 4, False, 4),
    ],
)
def test_qwen35_moe_gdn_head_routing(monkeypatch, backend, value_heads, decode, expected_qk_heads):
    model = import_module("fsdp_turbo.models.qwen.qwen3_5_moe.modeling_qwen3_5_moe")
    config = model.Qwen3_5MoeTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        gdn_implementation=backend,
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
    query, key, value = kernel.call_args.args[:3]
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
