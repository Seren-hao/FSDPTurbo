"""A missing optional linear-attention dependency must not unregister the core NPU ops."""

import importlib
import sys

import pytest


@pytest.mark.parametrize('missing_module', ['fla', 'fsdp_turbo.ops.npu.causal_conv1d'])
def test_core_npu_ops_register_without_optional_linear_attention_deps(monkeypatch, missing_module):
    pytest.importorskip('torch_npu')
    for name in list(sys.modules):
        if name == 'fsdp_turbo.ops.npu' or name.startswith('fsdp_turbo.ops.npu.'):
            monkeypatch.delitem(sys.modules, name)
    # A None entry makes ``import fla`` raise ImportError, as on an environment without flash-linear-attention.
    monkeypatch.setitem(sys.modules, missing_module, None)

    importlib.import_module('fsdp_turbo.ops.npu')

    from fsdp_turbo.ops.registry import _OPERATOR_REGISTRY

    for op in ('permute', 'unpermute'):
        assert 'npu' in _OPERATOR_REGISTRY[op], f'{op} lost its NPU implementation'
    importlib.import_module('fsdp_turbo.ops.chunk_gated_delta_rule')
    from fsdp_turbo.ops.registry import _BACKEND_REGISTRY

    for op in ('grouped_matmul', 'all2all_grouped_matmul', 'grouped_matmul_all2all'):
        assert op not in _OPERATOR_REGISTRY
        assert 'eager' in _BACKEND_REGISTRY[op]
        assert 'npu' in _BACKEND_REGISTRY[op]['ascendc'], f'{op} lost its NPU implementation'
    assert 'eager' in _BACKEND_REGISTRY['chunk_gated_delta_rule']
