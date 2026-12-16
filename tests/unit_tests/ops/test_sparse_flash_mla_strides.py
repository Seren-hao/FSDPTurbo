# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from unittest import mock

import pytest
import torch

from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla_ascendc as backend


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize("has_compressed", [False, True])
@pytest.mark.parametrize("prefix_view", [False, True])
def test_attention_normalizes_kv_strides_and_preserves_gradients(layout, has_compressed, prefix_view):
    original = torch.ones(2, 260, 512, dtype=torch.bfloat16, requires_grad=True)
    compressed = torch.ones(2, 4, 512, dtype=torch.bfloat16, requires_grad=True)
    original_view = original[1:2, 2:130]
    compressed_view = compressed[1:2, 1:2]
    if not prefix_view:
        original_view = original_view.clone(memory_format=torch.contiguous_format)
        compressed_view = compressed_view.clone(memory_format=torch.contiguous_format)
    if layout == "TND":
        original_view = original_view.squeeze(0)
        compressed_view = compressed_view.squeeze(0)
    elif prefix_view:
        assert original_view.is_contiguous()
        assert original_view.stride(0) != 128 * 512
        assert compressed_view.is_contiguous()
        assert compressed_view.stride(0) != 512

    query_shape = (1, 2, 1, 512) if layout == "BSND" else (2, 1, 512)
    query = torch.ones(query_shape, dtype=torch.bfloat16)
    captured = []

    def check_kernel_inputs(query, original_kv, compressed_kv, *args):
        expected_original = (65536, 512, 512, 1) if layout == "BSND" else (512, 512, 1)
        expected_compressed = (512, 512, 512, 1) if layout == "BSND" else (512, 512, 1)
        assert original_kv.stride() == expected_original
        torch.testing.assert_close(original_kv.squeeze(-2), original_view, rtol=0, atol=0)
        assert original_kv.dtype == original_view.dtype
        assert original_kv.device == original_view.device
        if not prefix_view or layout == "TND":
            assert original_kv.data_ptr() == original_view.data_ptr()
        result = original_kv.float().square().sum()
        if has_compressed:
            assert compressed_kv.stride() == expected_compressed
            torch.testing.assert_close(compressed_kv.squeeze(-2), compressed_view, rtol=0, atol=0)
            result = result + compressed_kv.float().square().sum()
        else:
            assert compressed_kv is None
        captured.append(True)
        return result

    kwargs = {}
    if layout == "TND":
        kwargs = dict(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            cu_seqlens_ori_kv=torch.tensor([0, 128], dtype=torch.int32),
            cu_seqlens_cmp_kv=torch.tensor([0, 1], dtype=torch.int32) if has_compressed else None,
        )
    with mock.patch.object(backend._SparseFlashMlaFunction, "apply", side_effect=check_kernel_inputs):
        result = backend._attention(
            query,
            original_view,
            compressed_view if has_compressed else None,
            None,
            torch.zeros(1),
            0.1,
            128 if has_compressed else 1,
            128,
            layout=layout,
            **kwargs,
        )
    assert captured == [True]
    result.backward()
    expected_gradient = torch.zeros_like(original)
    expected_gradient[1:2, 2:130] = 2
    torch.testing.assert_close(original.grad, expected_gradient, rtol=0, atol=0)
    if has_compressed:
        expected_compressed_gradient = torch.zeros_like(compressed)
        expected_compressed_gradient[1:2, 1:2] = 2
        torch.testing.assert_close(compressed.grad, expected_compressed_gradient, rtol=0, atol=0)
    else:
        assert compressed.grad is None


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize("ratio", [0, 1, None])
def test_uncompressed_attention_passes_one_ratio_to_cann(layout, ratio, monkeypatch):
    from types import SimpleNamespace

    calls = []

    def metadata(**kwargs):
        assert kwargs["cmp_ratio"] == 1
        assert kwargs["has_cmp_kv"] is False
        assert kwargs["cmp_residual_kv"] is None
        calls.append("metadata")
        return torch.empty(1)

    def forward(query, **kwargs):
        assert kwargs["cmp_ratio"] == 1
        assert kwargs["cmp_kv"] is None
        assert kwargs["cmp_residual_kv"] is None
        calls.append("forward")
        return torch.zeros_like(query), torch.zeros(query.shape[:-1])

    def backward(query, grad, result, lse, **kwargs):
        assert kwargs["cmp_ratio"] == 1
        assert kwargs["cmp_kv"] is None
        assert kwargs["cmp_residual_kv"] is None
        calls.append("backward")
        return torch.ones_like(query), torch.ones_like(kwargs["ori_kv"]), None, torch.ones_like(kwargs["sinks"])

    ops = SimpleNamespace(
        sparse_flash_mla_metadata=metadata,
        sparse_flash_mla_grad_metadata=metadata,
        sparse_flash_mla=forward,
        sparse_flash_mla_grad=backward,
    )
    monkeypatch.setattr(backend, "_get_cann_ops", lambda: ops)
    monkeypatch.setattr(backend, "_cmp_mask_mode", lambda *args: 0)
    backend._cached_forward_metadata.cache_clear()
    backend._cached_backward_metadata.cache_clear()
    query = torch.ones((1, 2, 1, 512) if layout == "BSND" else (2, 1, 512), dtype=torch.bfloat16, requires_grad=True)
    kv = torch.ones((1, 4, 512) if layout == "BSND" else (4, 512), dtype=torch.bfloat16, requires_grad=True)
    sinks = torch.zeros(1, requires_grad=True)
    kwargs = (
        {}
        if layout == "BSND"
        else dict(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            cu_seqlens_ori_kv=torch.tensor([0, 4], dtype=torch.int32),
        )
    )
    try:
        result = backend._attention(query, kv, None, None, sinks, 0.1, ratio, 4, layout=layout, **kwargs)
        result.sum().backward()
        assert calls == ["metadata", "forward", "metadata", "backward"]
        for value in (query, kv, sinks):
            torch.testing.assert_close(value.grad, torch.ones_like(value))
    finally:
        backend._cached_forward_metadata.cache_clear()
        backend._cached_backward_metadata.cache_clear()
