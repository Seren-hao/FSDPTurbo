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
