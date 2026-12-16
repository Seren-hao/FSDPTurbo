# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Check dense and packed layouts passed to NPU flash attention."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fsdp_turbo.ops import registry


@pytest.mark.parametrize(
    ('boundaries', 'expected_layout', 'expected_lengths'),
    [([0, 7], 'BSND', None), ([0, 3, 7], 'TND', [0, 3, 7])],
)
def test_packed_attention_preserves_cumulative_boundaries(monkeypatch, boundaries, expected_layout, expected_lengths):
    calls = []

    def fake_fusion_attention(query, key, value, head_num, layout, **kwargs):
        calls.append((query.shape, head_num, layout, kwargs))
        return (query,)

    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(npu_fusion_attention=fake_fusion_attention))
    monkeypatch.setattr(registry, 'register_op', lambda *args, **kwargs: lambda operator: operator)
    path = (
        Path(__file__).resolve().parents[3] / 'fsdp_turbo/ops/flash_attention/transformers_flash_attention_ascendc.py'
    )
    spec = importlib.util.spec_from_file_location('test_flash_attn_npu_impl', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    query = torch.randn(1, 7, 2, 4)

    output, _ = module.transformers_flash_attention_ascendc(
        None,
        query,
        query,
        query,
        is_causal=False,
        input_layout='1TND',
        cu_seq_lens_q=torch.tensor(boundaries),
        cu_seq_lens_k=torch.tensor(boundaries),
    )

    assert output.shape == query.shape
    assert len(calls) == 1
    shape, head_num, layout, kwargs = calls[0]
    assert shape == (query.shape if expected_layout == 'BSND' else query.shape[1:])
    assert head_num == 2
    assert layout == expected_layout
    assert kwargs['actual_seq_qlen'] == expected_lengths
    assert kwargs['actual_seq_kvlen'] == expected_lengths


@pytest.mark.parametrize(("batch_size", "fallback"), [(1, "cache"), (2, "mask"), (1, "lengths")])
def test_qwen35_moe_dense_bsnd_matches_bnsd(batch_size, fallback):
    if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != "npu":
        pytest.skip("requires NPU FlashAttention")

    from torch.utils._python_dispatch import TorchDispatchMode
    from fsdp_turbo.models.qwen.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention

    calls = []

    class RecordLayout(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.npu.npu_fusion_attention.default:
                calls.append((args[4], args[0].shape, args[1].shape, args[3]))
            return func(*args, **(kwargs or {}))

    config = SimpleNamespace(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        attention_dropout=0.0,
        attention_bias=False,
        rms_norm_eps=1e-6,
        _attn_implementation="flash_attention_2",
    )
    device = torch.accelerator.current_accelerator()
    layer = Qwen3_5MoeAttention(config, 0).to(device=device, dtype=torch.bfloat16)
    hidden = torch.randn(batch_size, 128, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(batch_size, 128, 32, device=device).repeat(1, 1, 2)
    positions = (angles.cos().bfloat16(), angles.sin().bfloat16())
    options = {"attention_mask": None}
    if fallback == "cache":
        options["past_key_values"] = SimpleNamespace(update=lambda key, value, layer_idx: (key, value))
    elif fallback == "mask":
        options["attention_mask"] = torch.ones(batch_size, 128, device=device, dtype=torch.bool)
    else:
        lengths = torch.tensor([0, 128], dtype=torch.int32, device=device)
        options.update(cu_seq_lens_q=lengths, cu_seq_lens_k=lengths)
    with RecordLayout():
        expected, _ = layer(hidden, positions, **options)
        actual, _ = layer(hidden, positions, attention_mask=None)
    assert calls == [
        ("BNSD", (batch_size, 4, 128, 128), (batch_size, 2, 128, 128), 4),
        ("BSND", (batch_size, 128, 4, 128), (batch_size, 128, 2, 128), 4),
    ]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    inputs = (hidden, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream)
    )
