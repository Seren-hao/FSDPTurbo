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

"""Pure-CPU contract tests for migrated sparse indexer/attention and Triton operators."""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch


def _import_backend_with_torch_npu_stub(monkeypatch, module_name: str, fake_torch_npu=None):
    from fsdp_turbo.ops import registry

    registry_backup = {
        op: {backend: dict(devices) for backend, devices in backends.items()}
        for op, backends in registry._BACKEND_REGISTRY.items()
    }
    monkeypatch.setattr(registry, "_BACKEND_REGISTRY", registry_backup)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu or MagicMock())
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    mod = importlib.import_module(module_name)
    monkeypatch.setitem(sys.modules, module_name, mod)
    return mod


def test_migrated_ops_registered_in_backend_registry_not_legacy():
    """All migrated operators must live in _BACKEND_REGISTRY with eager fallback, never legacy_registry."""
    import fsdp_turbo.ops  # noqa: F401
    from fsdp_turbo.ops.registry import _BACKEND_REGISTRY, _OPERATOR_REGISTRY

    legacy_removed = (
        "glm_lightning_indexer",
        "glm_lightning_indexer_catlass",
        "glm_lightning_indexer_tnd",
        "glm_sparse_flash_attention_catlass",
        "glm_sparse_flash_attention_tnd",
        "glm_sparse_flash_mla_catlass",
        "glm_sparse_flash_mla_tnd",
        "glm_indexer_kl_loss",
        "glm_indexer_kl_loss_tnd",
    )
    for name in legacy_removed:
        assert name not in _OPERATOR_REGISTRY, f"Legacy op {name!r} should be removed"

    migrated = (
        "causal_lightning_indexer",
        "indexer_kl_loss",
        "absorbed_sparse_flash_attention",
        "dual_bank_sparse_flash_mla",
        "dual_swiglu",
        "bf16_fp32_linear",
        "split_partial_rope",
        "leading_partial_rope",
        "partial_rope_hadamard",
    )
    for name in migrated:
        assert name in _BACKEND_REGISTRY, f"Migrated op {name!r} missing from _BACKEND_REGISTRY"
        assert "eager" in _BACKEND_REGISTRY[name], f"Migrated op {name!r} missing eager fallback"


def test_causal_lightning_indexer_flashinfer_and_torch_npu_fallback(monkeypatch):
    fake_npu = MagicMock()
    fake_npu.npu_lightning_indexer.side_effect = lambda q, k, w, **kw: (
        torch.zeros((q.shape[0], q.shape[1], 1, kw["sparse_count"]), dtype=torch.int32),
        torch.zeros((q.shape[0], q.shape[1], 1, kw["sparse_count"]), dtype=torch.float32),
    )
    mod = _import_backend_with_torch_npu_stub(
        monkeypatch,
        "fsdp_turbo.ops.causal_lightning_indexer.causal_lightning_indexer_ascendc",
        fake_npu,
    )
    calls = {}

    def _fake_li(q, k, w, **kw):
        calls["args"] = (q, k, w)
        calls["kw"] = kw
        return torch.zeros((q.shape[0], q.shape[1], 1, kw["topk_length"]), dtype=torch.int32), torch.empty(0)

    fake_fi = types.SimpleNamespace(glm_v5=types.SimpleNamespace(lightning_indexer=_fake_li))
    q = torch.randn(1, 8, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 1, 128, dtype=torch.bfloat16)
    w = torch.randn(1, 8, 32, dtype=torch.bfloat16)

    with (
        patch.dict(sys.modules, {"flashinfer": fake_fi}),
        patch.object(mod, "ensure_catlass_cache_dir"),
    ):
        idx, val = mod.causal_lightning_indexer_ascendc(q, k, w, topk=4, use_flashinfer=True)

    assert idx.shape == (1, 8, 4) and idx.dtype == torch.int32
    assert val is None
    assert calls["kw"] == {
        "actual_seq_lengths_query": None,
        "actual_seq_lengths_key": None,
        "layout": "BSND",
        "topk_length": 4,
        "sparse_mode": 1,
        "return_value": False,
    }

    # Missing flashinfer falls back to torch_npu.npu_lightning_indexer instead of eager.
    with patch.dict(sys.modules, {"flashinfer": None}):
        idx_fb, scores_fb = mod.causal_lightning_indexer_ascendc(q, k, w, topk=4, use_flashinfer=True)
    assert idx_fb.shape == (1, 8, 4) and scores_fb.shape == (1, 8, 4)
    fake_npu.npu_lightning_indexer.assert_called_once()


def test_absorbed_sfa_16k_uses_flashinfer_and_short_seq_falls_back_to_torch_npu(monkeypatch):
    fake_torch_npu = MagicMock()
    fake_torch_npu.npu_sparse_flash_attention.side_effect = lambda q, *a, **kw: (
        torch.zeros_like(q),
        torch.zeros(q.shape[0], 1, q.shape[1], q.shape[2]),
        torch.ones(q.shape[0], 1, q.shape[1], q.shape[2]),
    )
    fake_torch_npu.npu_sparse_flash_attention_grad.side_effect = lambda q, k, v, *a, **kw: (
        torch.ones_like(q),
        torch.full_like(k, 2.0),
        torch.full_like(v, 3.0),
        torch.ones_like(kw["query_rope"]),
        torch.ones_like(kw["key_rope"]),
    )
    mod = _import_backend_with_torch_npu_stub(
        monkeypatch,
        "fsdp_turbo.ops.absorbed_sparse_flash_attention.absorbed_sparse_flash_attention_ascendc",
        fake_torch_npu,
    )

    q_short = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    k_short = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    qr_short = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    kr_short = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    idx_short = torch.zeros(1, 4, 1, 4, dtype=torch.int32)
    out_short, _, _ = mod.absorbed_sparse_flash_attention_ascendc(q_short, k_short, qr_short, kr_short, idx_short, 0.25)
    out_short.sum().backward()
    fake_torch_npu.npu_sparse_flash_attention.assert_called_once()
    fake_torch_npu.npu_sparse_flash_attention_grad.assert_called_once()
    assert torch.all(k_short.grad == 5.0)

    seen = {}

    def _fake_sfa(q, k, v, idx, scale_value, **kw):
        seen["fwd"] = (scale_value, idx.shape[-1], kw)
        return (
            torch.zeros_like(q),
            torch.zeros(q.shape[0], 1, q.shape[1], q.shape[2]),
            torch.ones(q.shape[0], 1, q.shape[1], q.shape[2]),
        )

    def _fake_sfag(q, k, v, idx, dout, out, smax, ssum, scale_value, sparse_block_size, **kw):
        seen["bwd"] = (scale_value, sparse_block_size, kw)
        return (
            torch.ones_like(q),
            torch.full_like(k, 2.0),
            torch.full_like(v, 4.0),
            torch.ones_like(kw["query_rope"]),
            torch.ones_like(kw["key_rope"]),
            torch.empty(0),
        )

    fake_fi = types.SimpleNamespace(
        glm_v5=types.SimpleNamespace(sparse_flash_attention=_fake_sfa, sparse_flash_attention_grad=_fake_sfag)
    )
    q_catlass = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    k_catlass = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    qr_catlass = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    kr_catlass = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    with (
        patch.dict(sys.modules, {"flashinfer": fake_fi}),
        patch.object(mod, "ensure_catlass_cache_dir"),
    ):
        out_catlass, _, _ = mod._CatlassSFAFunction.apply(
            q_catlass, k_catlass, qr_catlass, kr_catlass, idx_short, 0.125
        )
        out_catlass.sum().backward()

    assert seen["fwd"][0] == 0.125
    assert seen["fwd"][1] == 2048
    assert seen["fwd"][2]["attention_mode"] == 2 and seen["fwd"][2]["return_softmax_lse"] is True
    assert seen["bwd"][0] == 0.125 and seen["bwd"][1] == 1
    assert seen["bwd"][2]["attention_mode"] == 0
    assert torch.all(k_catlass.grad == 6.0)


def test_dual_bank_smla_bsnd_tnd_and_unsupported_fallback(monkeypatch):
    mod = _import_backend_with_torch_npu_stub(
        monkeypatch,
        "fsdp_turbo.ops.dual_bank_sparse_flash_mla.dual_bank_sparse_flash_mla_ascendc",
    )
    seen = {"fwd": [], "bwd": []}

    def _fake_csa(q, ori, cmp, idx, topk_len, qr, ori_r, cmp_r, **kw):
        seen["fwd"].append((q.ndim, kw))
        lse_shape = (q.shape[0], 1, q.shape[1], q.shape[2]) if q.ndim == 4 else (1, q.shape[0], q.shape[1])
        return torch.zeros_like(q), torch.zeros(lse_shape, dtype=torch.float32)

    def _fake_grad(q, dout, out, lse, ori, cmp, idx, scale, cmp_ratio, **kw):
        seen["bwd"].append((scale, cmp_ratio, lse.shape, set(kw.keys())))
        return (
            torch.ones_like(q),
            torch.full_like(ori, 2.0),
            torch.full_like(cmp, 3.0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.ones_like(kw["query_rope"]),
            torch.ones_like(kw["ori_key_rope"]),
            torch.ones_like(kw["cmp_key_rope"]),
        )

    fake_fi = types.SimpleNamespace(
        glm_v5=types.SimpleNamespace(sparse_flash_mla_csa=_fake_csa, sparse_flash_mla_grad=_fake_grad)
    )

    with (
        patch.dict(sys.modules, {"flashinfer": fake_fi}),
        patch.object(mod, "ensure_catlass_cache_dir"),
    ):
        q = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
        ori = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        cmp = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        qr = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
        orir = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
        cmpr = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.zeros(1, 4, 1, 8, dtype=torch.int32)
        out = mod._FlashInferSMLACSAFunction.apply(q, ori, cmp, idx, qr, orir, cmpr, 0.25, 1)
        out.sum().backward()
        assert torch.all(ori.grad == 2.0) and torch.all(cmp.grad == 3.0)

        qt = torch.randn(4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
        orit = torch.randn(4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        cmpt = torch.randn(4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        qrt = torch.randn(4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
        orirt = torch.randn(4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
        cmprt = torch.randn(4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
        idxt = torch.zeros(4, 1, 8, dtype=torch.int32)
        cu = torch.tensor([0, 2, 4], dtype=torch.int32)
        out_t = mod._FlashInferSMLATNDHybridFunction.apply(qt, orit, cmpt, idxt, qrt, orirt, cmprt, 0.25, cu, cu, cu)
        out_t.sum().backward()
        assert torch.all(orit.grad == 2.0) and torch.all(cmpt.grad == 3.0)

    # Unsupported non-16K shape falls back to eager cleanly instead of raising NotImplementedError.
    fallback_out = mod.dual_bank_sparse_flash_mla_ascendc(q, ori, cmp, idx, qr, orir, cmpr, 0.25)
    assert fallback_out.shape == q.shape

    assert seen["fwd"][0][0] == 4 and seen["fwd"][0][1]["return_softmax_lse"] is True
    assert seen["fwd"][1][0] == 3 and "cu_seqlens_q" in seen["fwd"][1][1]
    assert len(seen["bwd"]) == 3
    for scale, ratio, _, kw_keys in seen["bwd"]:
        assert scale == 0.25 and ratio == 1
        assert kw_keys == {"query_rope", "ori_key_rope", "cmp_key_rope"}


def test_as_npu_nd_casts_non_nd_format_to_acl_format_nd():
    """Verify 4D NCHW (format 0) NPU tensors are cast to ND (format 2) before flashinfer.glm_v5."""
    from fsdp_turbo.ops._sparse_utils import as_npu_nd

    cast_calls = []
    fmts = iter([0, 2])

    class _FakeNpuFmt:
        @staticmethod
        def get_npu_format(_tensor):
            return next(fmts)

        @staticmethod
        def npu_format_cast(tensor, fmt):
            cast_calls.append(fmt)
            return tensor

    class _FakeNpuTensor:
        device = types.SimpleNamespace(type="npu")

        def detach(self):
            return self

        def contiguous(self):
            return self

    sample = _FakeNpuTensor()
    assert as_npu_nd(sample, _FakeNpuFmt) is sample
    assert cast_calls == [2]
    assert as_npu_nd(sample, _FakeNpuFmt) is sample
    assert cast_calls == [2]


def test_triton_migrated_ops_import_without_triton_and_run_eager(monkeypatch):
    """Migrated Triton ops must import cleanly when triton is absent and compute eager fwd/bwd on CPU."""
    from fsdp_turbo.ops import registry

    registry_backup = {
        op: {backend: dict(devices) for backend, devices in backends.items()}
        for op, backends in registry._BACKEND_REGISTRY.items()
    }
    monkeypatch.setattr(registry, "_BACKEND_REGISTRY", registry_backup)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "triton.language", None)

    op_modules = (
        "dual_swiglu",
        "bf16_fp32_linear",
        "split_partial_rope",
        "leading_partial_rope",
        "partial_rope_hadamard",
    )
    for name in op_modules:
        for suffix in ("", f".{name}", f".{name}_triton"):
            monkeypatch.delitem(sys.modules, f"fsdp_turbo.ops.{name}{suffix}", raising=False)

    dual_swiglu = importlib.import_module("fsdp_turbo.ops.dual_swiglu").dual_swiglu
    bf16_fp32_linear = importlib.import_module("fsdp_turbo.ops.bf16_fp32_linear").bf16_fp32_linear
    split_partial_rope = importlib.import_module("fsdp_turbo.ops.split_partial_rope").split_partial_rope
    leading_partial_rope = importlib.import_module("fsdp_turbo.ops.leading_partial_rope").leading_partial_rope
    partial_rope_hadamard = importlib.import_module("fsdp_turbo.ops.partial_rope_hadamard").partial_rope_hadamard

    torch.manual_seed(0)
    gate = torch.randn(2, 8, requires_grad=True)
    up = torch.randn(2, 8, requires_grad=True)
    y_glu = dual_swiglu(gate, up)
    assert torch.allclose(y_glu, torch.nn.functional.silu(gate) * up)
    y_glu.sum().backward()
    assert gate.grad is not None and up.grad is not None

    x_lin = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    w_lin = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    y_lin = bf16_fp32_linear(x_lin, w_lin)
    assert y_lin.dtype == torch.float32
    assert torch.allclose(y_lin, torch.nn.functional.linear(x_lin.float(), w_lin))
    y_lin.sum().backward()
    assert x_lin.grad is not None and w_lin.grad is not None

    query = torch.randn(1, 4, 2, 16, requires_grad=True)
    cos_half = torch.ones(4, 4)
    sin_half = torch.zeros(4, 4)
    q_nope, q_rope = split_partial_rope(query, cos_half, sin_half)
    assert q_nope.shape == (1, 4, 2, 8) and q_rope.shape == (1, 4, 2, 8)
    assert torch.allclose(q_nope, query[..., :8]) and torch.allclose(q_rope, query[..., 8:])
    (q_nope.sum() + q_rope.sum()).backward()
    assert query.grad is not None

    x_lead = torch.randn(1, 4, 2, 16, requires_grad=True)
    y_lead = leading_partial_rope(x_lead, cos_half, sin_half)
    assert y_lead.shape == x_lead.shape
    assert torch.allclose(y_lead[..., :4], x_lead[..., 0:8:2])
    assert torch.allclose(y_lead[..., 4:8], x_lead[..., 1:8:2])
    assert torch.allclose(y_lead[..., 8:], x_lead[..., 8:])
    y_lead.sum().backward()
    assert x_lead.grad is not None

    x_had = torch.randn(1, 4, 2, 16, requires_grad=True)
    y_had = partial_rope_hadamard(x_had, cos_half, sin_half)
    assert y_had.shape == x_had.shape
    y_had.sum().backward()
    assert x_had.grad is not None


def test_sparse_indexer_and_attention_eager_bsnd_and_tnd_cpu():
    """Verify eager BSND/TND fallbacks including K < topk padding and autograd."""
    from fsdp_turbo.ops.absorbed_sparse_flash_attention import absorbed_sparse_flash_attention
    from fsdp_turbo.ops.causal_lightning_indexer import causal_lightning_indexer
    from fsdp_turbo.ops.dual_bank_sparse_flash_mla import dual_bank_sparse_flash_mla

    torch.manual_seed(0)
    idx_q = torch.randn(1, 3, 2, 8)
    idx_k = torch.randn(1, 3, 1, 8)
    idx_w = torch.randn(1, 3, 2)
    bsnd_idx, bsnd_scores = causal_lightning_indexer(idx_q, idx_k, idx_w, topk=5)
    assert bsnd_idx.shape == (1, 3, 5) and bsnd_scores.shape == (1, 3, 5)
    assert torch.all(bsnd_idx[..., 3:] == -1)

    tnd_ends = torch.tensor([2, 3], dtype=torch.int32)
    tnd_idx, tnd_scores = causal_lightning_indexer(
        idx_q[0], idx_k[0], idx_w[0], topk=4, actual_seq_lengths_query=tnd_ends, actual_seq_lengths_key=tnd_ends
    )
    assert tnd_idx.shape == (3, 4) and tnd_scores.shape == (3, 4)

    q_sfa = torch.randn(1, 4, 2, 8, requires_grad=True)
    k_sfa = torch.randn(1, 4, 1, 8, requires_grad=True)
    qr_sfa = torch.randn(1, 4, 2, 4, requires_grad=True)
    kr_sfa = torch.randn(1, 4, 1, 4, requires_grad=True)
    idx_bsnd = torch.tensor([[[[0, -1]], [[0, 1]], [[0, 2]], [[1, 3]]]], dtype=torch.int32)
    out_sfa, smax, ssum = absorbed_sparse_flash_attention(q_sfa, k_sfa, qr_sfa, kr_sfa, idx_bsnd, 0.25)
    assert out_sfa.shape == q_sfa.shape
    assert smax.shape == (1, 1, 4, 2) and ssum.shape == (1, 1, 4, 2)
    out_sfa.sum().backward()
    assert q_sfa.grad is not None and k_sfa.grad is not None

    q_tnd = torch.randn(4, 2, 8, requires_grad=True)
    k_tnd = torch.randn(4, 1, 8, requires_grad=True)
    qr_tnd = torch.randn(4, 2, 4, requires_grad=True)
    kr_tnd = torch.randn(4, 1, 4, requires_grad=True)
    idx_tnd = torch.tensor([[0, -1], [0, 1], [0, -1], [0, 1]], dtype=torch.int32)
    seq_ends = torch.tensor([2, 4], dtype=torch.int32)
    out_tnd_sfa, smax_tnd, ssum_tnd = absorbed_sparse_flash_attention(
        q_tnd, k_tnd, qr_tnd, kr_tnd, idx_tnd, 0.25, actual_seq_lengths_query=seq_ends, actual_seq_lengths_kv=seq_ends
    )
    assert out_tnd_sfa.shape == q_tnd.shape and smax_tnd.shape == (1, 4, 2) and ssum_tnd.shape == (1, 4, 2)
    out_tnd_sfa.sum().backward()
    assert q_tnd.grad is not None and k_tnd.grad is not None

    q_mla = torch.randn(1, 4, 2, 8, requires_grad=True)
    ori_mla = torch.randn(1, 4, 1, 8, requires_grad=True)
    cmp_mla = torch.randn(1, 4, 1, 8, requires_grad=True)
    qr_mla = torch.randn(1, 4, 2, 4, requires_grad=True)
    orir_mla = torch.randn(1, 4, 1, 4, requires_grad=True)
    cmpr_mla = torch.randn(1, 4, 1, 4, requires_grad=True)
    out_mla = dual_bank_sparse_flash_mla(
        q_mla, ori_mla, cmp_mla, idx_bsnd, qr_mla, orir_mla, cmpr_mla, 0.25, ori_win_left=2, ori_win_right=0
    )
    assert out_mla.shape == q_mla.shape
    out_mla.sum().backward()
    assert ori_mla.grad is not None and cmp_mla.grad is not None

    cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
    q_mla_tnd = torch.randn(4, 2, 8, requires_grad=True)
    ori_tnd = torch.randn(4, 1, 8, requires_grad=True)
    cmp_tnd = torch.randn(4, 1, 8, requires_grad=True)
    qr_mla_tnd = torch.randn(4, 2, 4, requires_grad=True)
    orir_tnd = torch.randn(4, 1, 4, requires_grad=True)
    cmpr_tnd = torch.randn(4, 1, 4, requires_grad=True)
    out_mla_tnd = dual_bank_sparse_flash_mla(
        q_mla_tnd,
        ori_tnd,
        cmp_tnd,
        idx_tnd,
        qr_mla_tnd,
        orir_tnd,
        cmpr_tnd,
        0.25,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_ori_kv=cu_seqlens,
        cu_seqlens_cmp_kv=cu_seqlens,
        ori_win_left=2,
        ori_win_right=0,
    )
    assert out_mla_tnd.shape == q_mla_tnd.shape
    out_mla_tnd.sum().backward()
    assert ori_tnd.grad is not None and cmp_tnd.grad is not None


def test_tnd_indexer_kl_loss_masks_trailing_padding():
    """Trailing TND padding rows must contribute zero KL and zero Indexer gradients."""
    from fsdp_turbo.ops.indexer_kl_loss import indexer_kl_loss

    torch.manual_seed(0)
    t_valid, t_pad, h, d, dr, hi, di = 6, 2, 4, 8, 4, 2, 8
    t_all = t_valid + t_pad
    q = torch.randn(t_all, h, d)
    kv = torch.randn(t_all, 1, d)
    qr = torch.randn(t_all, h, dr)
    kr = torch.randn(t_all, 1, dr)
    qi_full = torch.randn(t_all, hi, di, requires_grad=True)
    ki_full = torch.randn(t_all, 1, di, requires_grad=True)
    w_full = torch.randn(t_all, hi, requires_grad=True)
    idx_all = torch.tensor(
        [
            [0, -1, -1, -1],
            [0, 1, -1, -1],
            [0, 1, 2, -1],
            [0, -1, -1, -1],
            [0, 1, -1, -1],
            [0, 1, 2, -1],
            [0, -1, -1, -1],
            [0, 1, -1, -1],
        ],
        dtype=torch.int32,
    )
    q_mask = torch.tensor([True] * t_valid + [False] * t_pad)
    dummy = torch.zeros(t_all)
    loss_masked = indexer_kl_loss(
        q,
        kv,
        qi_full,
        ki_full,
        w_full,
        idx_all,
        dummy,
        dummy,
        0.5,
        qr,
        kr,
        actual_seq_qlen=[3, 6, 8],
        actual_seq_klen=[3, 6, 8],
        total_tokens=t_valid,
        query_mask=q_mask,
    )
    loss_masked.backward()

    qi_ref = qi_full.detach()[:t_valid].clone().requires_grad_(True)
    ki_ref = ki_full.detach()[:t_valid].clone().requires_grad_(True)
    w_ref = w_full.detach()[:t_valid].clone().requires_grad_(True)
    loss_ref = indexer_kl_loss(
        q[:t_valid],
        kv[:t_valid],
        qi_ref,
        ki_ref,
        w_ref,
        idx_all[:t_valid],
        dummy[:t_valid],
        dummy[:t_valid],
        0.5,
        qr[:t_valid],
        kr[:t_valid],
        actual_seq_qlen=[3, 6],
        actual_seq_klen=[3, 6],
        total_tokens=t_valid,
    )
    loss_ref.backward()

    assert torch.allclose(loss_masked, loss_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(qi_full.grad[:t_valid], qi_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.all(qi_full.grad[t_valid:] == 0)
    assert torch.allclose(ki_full.grad[:t_valid], ki_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.all(ki_full.grad[t_valid:] == 0)
    assert torch.allclose(w_full.grad[:t_valid], w_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.all(w_full.grad[t_valid:] == 0)


def test_tnd_split_rejects_video_inputs():
    """Packed-TND batch splitting must explicitly reject video inputs instead of silently ignoring them."""
    pytest.importorskip("transformers.models.glm_loop")
    from fsdp_turbo.models.glm.glm54.context_parallel import split_glm54_tnd_batch

    dummy_model = types.SimpleNamespace(tnd_context_parallel=object())
    batch = {
        "input_ids": torch.ones((1, 8), dtype=torch.long),
        "cu_seqlens": torch.tensor([0, 8], dtype=torch.int32),
        "pixel_values_videos": torch.randn(4, 16),
    }
    with pytest.raises(NotImplementedError, match="video inputs"):
        split_glm54_tnd_batch(dummy_model, batch)

    batch_grid = {
        "input_ids": torch.ones((1, 8), dtype=torch.long),
        "cu_seqlens": torch.tensor([0, 8], dtype=torch.int32),
        "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }
    with pytest.raises(NotImplementedError, match="video inputs"):
        split_glm54_tnd_batch(dummy_model, batch_grid)


def test_glm54_text_model_empty_mask_fastpath_guards(monkeypatch):
    """Empty-dict attention_mask fastpath must only trigger when CATLASS SFA/SMLA constraints hold."""
    pytest.importorskip("transformers.models.glm_loop")
    from fsdp_turbo.models.glm.glm54 import modeling_glm54 as m54

    captured = []

    def _fake_super_forward(self, input_ids=None, attention_mask=None, **kwargs):
        captured.append(attention_mask)
        return "ok"

    monkeypatch.setattr(m54.hf.GlmLoopTextModel, "forward", _fake_super_forward)

    class _FakeTensor:
        def __init__(self, shape, dtype=torch.bfloat16, dev_type="npu"):
            self.shape = shape
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=dev_type)

    monkeypatch.setattr(m54.torch, "empty", lambda shape, dtype=None, device=None: ("EMPTY", shape, dtype, device.type))

    def _run(shape, dtype=torch.bfloat16, dev_type="npu", topk=2048, loop_cycles=2, heads=64, kv_lora=512):
        captured.clear()
        obj = object.__new__(m54.Glm54TextModel)
        obj.__dict__.update(
            {
                "cp_runtime": None,
                "config": types.SimpleNamespace(
                    index_topk=topk,
                    loop_cycles=loop_cycles,
                    num_attention_heads=heads,
                    kv_lora_rank=kv_lora,
                ),
                "_modules": {},
                "embed_tokens": types.SimpleNamespace(weight=types.SimpleNamespace(dtype=dtype)),
            }
        )
        m54.Glm54TextModel.forward(obj, inputs_embeds=_FakeTensor(shape, dtype, dev_type), attention_mask=None)
        return captured[0]

    res_16k = _run((1, 16384, 64))
    assert isinstance(res_16k, dict) and set(res_16k.keys()) == {"indexed_attention", "sliding_attention"}
    assert _run((1, 4096, 64), loop_cycles=2) is None
    assert _run((1, 16384, 64), topk=4096) is None
    assert _run((1, 16384, 64), dtype=torch.float32) is None
    assert _run((2, 16384, 64)) is None
    assert _run((1, 16384, 64), dev_type="cpu") is None
