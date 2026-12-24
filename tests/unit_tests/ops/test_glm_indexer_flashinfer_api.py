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
"""Pure-CPU contract tests for ``flashinfer.glm_v5.*`` calls in ``ops/npu/glm_indexer.py``."""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import torch


def _import_npu_glm_indexer_with_stubs(fake_torch_npu=None):
    fake_npu = fake_torch_npu or MagicMock()
    with patch.dict(sys.modules, {"torch_npu": fake_npu}):
        sys.modules.pop("fsdp_turbo.ops.npu.glm_indexer", None)
        mod = importlib.import_module("fsdp_turbo.ops.npu.glm_indexer")
    return mod


def test_lightning_indexer_catlass_calls_flashinfer_glm_v5():
    mod = _import_npu_glm_indexer_with_stubs()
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
        idx, val = mod.lightning_indexer_catlass_npu(q, k, w, topk=4)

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


def test_sfa_16k_uses_flashinfer_glm_v5_and_short_seq_falls_back_to_torch_npu():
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
    mod = _import_npu_glm_indexer_with_stubs(fake_torch_npu)

    # 1. Non-16K shape -> native torch_npu BSND fallback
    q_s = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    k_s = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    qr_s = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    kr_s = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    idx_s = torch.zeros(1, 4, 1, 4, dtype=torch.int32)
    out_s, _, _ = mod.sparse_flash_attention_catlass_npu(q_s, k_s, qr_s, kr_s, idx_s, 0.25)
    out_s.sum().backward()
    fake_torch_npu.npu_sparse_flash_attention.assert_called_once()
    fake_torch_npu.npu_sparse_flash_attention_grad.assert_called_once()
    assert torch.all(k_s.grad == 5.0)

    # 2. Direct _CatlassSFAFunction -> upstream flashinfer.glm_v5 SFA / SFAG contract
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
    q_c = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    k_c = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    qr_c = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    kr_c = torch.randn(1, 4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    with (
        patch.dict(sys.modules, {"flashinfer": fake_fi}),
        patch.object(mod, "ensure_catlass_cache_dir"),
    ):
        out_c, _, _ = mod._CatlassSFAFunction.apply(q_c, k_c, qr_c, kr_c, idx_s, 0.125)
        out_c.sum().backward()

    assert seen["fwd"][0] == 0.125
    assert seen["fwd"][1] == 2048
    assert seen["fwd"][2]["attention_mode"] == 2 and seen["fwd"][2]["return_softmax_lse"] is True
    assert seen["bwd"][0] == 0.125 and seen["bwd"][1] == 1
    assert seen["bwd"][2]["attention_mode"] == 0
    assert torch.all(k_c.grad == 6.0)


def test_smla_bsnd_and_tnd_call_flashinfer_glm_v5():
    mod = _import_npu_glm_indexer_with_stubs()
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
        # BSND path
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

        # TND hybrid path (2 docs: [2, 2])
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

    assert seen["fwd"][0][0] == 4 and seen["fwd"][0][1]["return_softmax_lse"] is True
    assert seen["fwd"][1][0] == 3 and "cu_seqlens_q" in seen["fwd"][1][1]
    assert len(seen["bwd"]) == 3  # 1 BSND + 2 TND docs
    for scale, ratio, _, kw_keys in seen["bwd"]:
        assert scale == 0.25 and ratio == 1
        assert kw_keys == {"query_rope", "ori_key_rope", "cmp_key_rope"}
def test_as_npu_nd_casts_non_nd_format_to_acl_format_nd():
    """Verify 4D NCHW (format 0) NPU tensors are cast to ND (format 2) before flashinfer.glm_v5."""
    cast_calls = []
    fmts = iter([0, 2])

    class _FakeNpuFmt:
        @staticmethod
        def get_npu_format(_t):
            return next(fmts)

        @staticmethod
        def npu_format_cast(t, fmt):
            cast_calls.append(fmt)
            return t

    class _FakeNpuTensor:
        device = types.SimpleNamespace(type="npu")
        def detach(self): return self
        def contiguous(self): return self

    mod = _import_npu_glm_indexer_with_stubs(_FakeNpuFmt)
    x = _FakeNpuTensor()
    # First call sees format=0 (NCHW) -> casts to format=2 (ND)
    assert mod._as_npu_nd(x) is x
    assert cast_calls == [2]
    # Second call sees format=2 (ND) -> skips format cast
    assert mod._as_npu_nd(x) is x
    assert cast_calls == [2]


def test_glm54_ops_imports_cleanly_without_triton(monkeypatch):
    """Ensure glm54_ops can be imported on CPU-only environments where triton is absent."""
    import importlib.util
    from pathlib import Path

    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "triton.language", None)
    ops_path = (
        Path(__file__).resolve().parents[3]
        / "fsdp_turbo"
        / "models"
        / "glm"
        / "glm54"
        / "glm54_ops.py"
    )
    spec = importlib.util.spec_from_file_location("_glm54_ops_no_triton", ops_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.HAS_TRITON is False
    assert callable(mod.dual_swiglu)
    assert callable(mod.split_partial_rope_bsnd)


def test_tnd_indexer_kl_loss_masks_trailing_padding():
    """Trailing TND padding rows must contribute zero KL and zero Indexer gradients."""
    from fsdp_turbo.ops.glm_indexer import indexer_kl_loss_tnd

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
    loss_masked = indexer_kl_loss_tnd(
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
        [3, 6, 8],
        [3, 6, 8],
        total_tokens=t_valid,
        query_mask=q_mask,
    )
    loss_masked.backward()

    qi_ref = qi_full.detach()[:t_valid].clone().requires_grad_(True)
    ki_ref = ki_full.detach()[:t_valid].clone().requires_grad_(True)
    w_ref = w_full.detach()[:t_valid].clone().requires_grad_(True)
    loss_ref = indexer_kl_loss_tnd(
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
        [3, 6],
        [3, 6],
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
    import pytest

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
    import pytest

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

    # Exact 16K bf16 B=1 H=64 R=512 K=2048 -> triggers fastpath dict
    res_16k = _run((1, 16384, 64))
    assert isinstance(res_16k, dict) and set(res_16k.keys()) == {"indexed_attention", "sliding_attention"}
    # Short variable-length S=4096 with loop_cycles=2 -> must NOT trigger fastpath (SMLA requires 16384)
    assert _run((1, 4096, 64), loop_cycles=2) is None
    # index_topk > 2048 at S=16384 -> must NOT trigger fastpath
    assert _run((1, 16384, 64), topk=4096) is None
    # Non-bf16 dtype -> must NOT trigger fastpath
    assert _run((1, 16384, 64), dtype=torch.float32) is None
    # Batch > 1 -> must NOT trigger fastpath
    assert _run((2, 16384, 64)) is None
    # CPU -> must NOT trigger fastpath
    assert _run((1, 16384, 64), dev_type="cpu") is None
