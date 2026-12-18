# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""OpReplay tests with an in-memory cache and optional AscendC GDN coverage."""

import inspect
import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from fsdp_turbo.memory.op_replay.op_replay import (
    OpReplayController,
    OpReplayPatcher,
    OpReplayScope,
    OpReplayScopeConfig,
    OpReplaySession,
    _get_rng_snapshot,
    _parse_op_list,
    _set_rng_snapshot,
    _default_cache_ops,
    apply_op_replay_inplace,
    build_op_replay_context_fn,
)


class _StubCache:
    """Duck-typed SwapCache stand-in: put/pop over an in-memory dict."""

    def __init__(self):
        self.store = {}
        self._next = 0

    def put(self, tensor, quantizer=None):
        handle = f"h{self._next}"
        self._next += 1
        self.store[handle] = tensor
        return handle

    def pop(self, handle):
        return self.store.pop(handle, None)


class TestOpListParsing:
    def test_none_passthrough(self):
        assert _parse_op_list(None) is None

    def test_valid_names_resolve(self):
        ops = _parse_op_list(["aten.mm.default", "aten.addmm.default"])
        assert ops == {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}

    def test_invalid_name_raises(self):
        with pytest.raises(ValueError, match="Invalid op-replay op name"):
            _parse_op_list(["aten.no_such_op_xyz.default"])

    def test_fla_op_registers_on_first_lookup(self, monkeypatch):
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, MemoryConfig

        namespace = SimpleNamespace()
        packet = torch.ops.aten.mm
        load = Mock(side_effect=lambda: setattr(namespace, "npu_chunk_gated_delta_rule_fwd", packet))
        monkeypatch.setattr(torch.ops, "fla_npu_stable", namespace)
        monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(_stable=SimpleNamespace(load=load)))
        op_name = "fla_npu_stable.npu_chunk_gated_delta_rule_fwd.default"

        scope = OpReplayScopeConfig(apply_modules=["linear_attn"], cache_ops=[op_name])
        config = FSDPTurboConfig(memory=MemoryConfig(recompute=True, op_replay_scopes=[scope]))
        assert _parse_op_list(["aten.mm.default"]) == {packet.default}
        load.assert_not_called()
        assert OpReplayScope.from_config(config.memory.op_replay_scopes[0]).cache_ops == {packet.default}
        assert _parse_op_list([op_name]) == {packet.default}
        load.assert_called_once_with()

    def test_gdn_replay_only_selects_the_requested_op(self, monkeypatch):
        fused = SimpleNamespace(npu_chunk_gated_delta_rule_fwd=torch.ops.aten.mm)
        core = SimpleNamespace(chunk_gdn_core_fwd=torch.ops.aten.addmm)
        monkeypatch.setattr(torch.ops, "fla_npu_stable", fused)
        monkeypatch.setattr(torch.ops, "fsdp_turbo", core)
        assert _parse_op_list(["fla_npu_stable.npu_chunk_gated_delta_rule_fwd.default"]) == {torch.ops.aten.mm.default}
        assert _parse_op_list(["fsdp_turbo.chunk_gdn_core_fwd.default"]) == {torch.ops.aten.addmm.default}

    def test_missing_fla_library_reports_requested_op(self, monkeypatch):
        monkeypatch.setattr(torch.ops, "fla_npu_stable", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", None)
        with pytest.raises(ValueError, match="fla_npu_stable.npu_chunk_gated_delta_rule_fwd.default") as error:
            _parse_op_list(["fla_npu_stable.npu_chunk_gated_delta_rule_fwd.default"])
        assert isinstance(error.value.__cause__, ImportError)

    def test_default_whitelist_nonempty(self):
        ops = _default_cache_ops()
        # The aten SDPA entry resolves on every platform (the npu.* entry is
        # skipped tolerantly off-NPU), so this holds in CPU-only UTs too.
        assert torch.ops.aten._scaled_dot_product_flash_attention.default in ops


class TestScope:
    def test_none_whitelist_falls_back_to_default(self):
        scope = OpReplayScope(cache_ops=None)
        assert torch.ops.aten._scaled_dot_product_flash_attention.default in scope.cache_ops

    def test_explicit_empty_whitelist_stays_empty(self):
        scope = OpReplayScope(cache_ops=set())
        assert scope.cache_ops == set()

    def test_from_config(self):
        cfg = OpReplayScopeConfig(cache_ops=["aten.mm.default"], save_rng=False, name="cfg")
        scope = OpReplayScope.from_config(cfg)
        assert scope.cache_ops == {torch.ops.aten.mm.default}
        assert scope.save_rng is False
        assert scope.name == "cfg"

    def test_from_config_defaults(self):
        scope = OpReplayScope.from_config(OpReplayScopeConfig())
        assert torch.ops.aten._scaled_dot_product_flash_attention.default in scope.cache_ops
        assert scope.save_rng is True


class TestRngSnapshot:
    def test_cpu_roundtrip(self):
        torch.manual_seed(0)
        _get_rng_snapshot()
        snap = _get_rng_snapshot()
        expected = torch.randn(4)
        _set_rng_snapshot(snap)
        assert torch.equal(torch.randn(4), expected)


class TestZoneStack:
    def test_innermost_wins(self):
        s1, s2 = OpReplayScope(name="s1"), OpReplayScope(name="s2")
        controller = OpReplayController([s1, s2], _StubCache())
        session = OpReplaySession(controller)
        assert session.zone_scope is None
        with controller.replay_zone(s1):
            assert session.zone_scope is s1
            with controller.replay_zone(s2):
                assert session.zone_scope is s2
            assert session.zone_scope is s1
        assert session.zone_scope is None


class TestBuildContextFnGuards:
    def test_empty_scopes_disables(self):
        assert build_op_replay_context_fn(nn.Linear(2, 2), [], False, None) is None

    def test_reentrant_checkpoint_skips(self, caplog):
        with caplog.at_level(logging.WARNING):
            assert build_op_replay_context_fn(nn.Linear(2, 2), [OpReplayScopeConfig()], True, None) is None
        assert "use_reentrant" in caplog.text

    def test_missing_cache_raises(self):
        with pytest.raises(ValueError, match="shared SwapCache"):
            build_op_replay_context_fn(nn.Linear(2, 2), [OpReplayScopeConfig()], False, None)


class TestPatcher:
    def test_patch_and_first_scope_wins(self):
        model = nn.Sequential(nn.Linear(2, 2))
        controller = OpReplayController([], _StubCache())
        s1, s2 = OpReplayScope(name="s1"), OpReplayScope(name="s2")
        apply_op_replay_inplace(model, ["0"], controller, s1)
        assert isinstance(model[0].forward, OpReplayPatcher)
        apply_op_replay_inplace(model, ["0"], controller, s2)
        assert model[0].forward.scope is s1

    def test_signature_exposed(self):
        model = nn.Linear(2, 2)
        controller = OpReplayController([], _StubCache())
        apply_op_replay_inplace(model, [""], controller, OpReplayScope())
        assert "input" in str(inspect.signature(model.forward))


class TestCachingAndReplaying:
    @pytest.mark.parametrize("packed", [False, True])
    def test_external_gdn_replays_core_without_normalization(self, packed, monkeypatch):
        if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != "npu":
            pytest.skip("requires the AscendC GDN kernel")
        pytest.importorskip("fla_npu")
        norm = pytest.importorskip("mindspeed_ops.api.triton.l2norm")
        from importlib import import_module
        from torch.utils.checkpoint import checkpoint
        from fsdp_turbo.ops import registry
        from fsdp_turbo.ops.chunk_gated_delta_rule import chunk_gated_delta_rule

        monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
        monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
        registry.set_ops_backend_config({"chunk_gated_delta_rule": "ascendc"})
        device = torch.accelerator.current_accelerator()
        lengths = torch.tensor([0, 63, 128], device=device, dtype=torch.int64) if packed else None
        options = dict(use_qk_l2norm_in_kernel=True, cu_seqlens=lengths, output_final_state=packed)
        q, k, v = [
            torch.randn(1, 128, heads, 128, device=device, dtype=torch.bfloat16).requires_grad_()
            for heads in (16, 16, 32)
        ]
        g = (-torch.rand(1, 128, 32, device=device)).requires_grad_()
        beta = torch.rand_like(g, dtype=v.dtype).requires_grad_()
        inputs = (q, k, v, g, beta)
        grad_inputs = inputs
        if packed:
            initial_state = torch.zeros(2, 32, 128, 128, device=device, dtype=v.dtype, requires_grad=True)
            options["initial_state"] = initial_state
            grad_inputs = (*inputs, initial_state)
        grad = torch.randn_like(v)
        fused, fused_state = chunk_gated_delta_rule(*inputs, **options)
        fused_grads = torch.autograd.grad(fused, grad_inputs, grad)

        class GDN(nn.Module):
            def forward(self, *args):
                return chunk_gated_delta_rule(*args, **options, qk_l2norm_mode="external")

        root = nn.ModuleDict({"gdn": GDN()})
        reference, state = root["gdn"](*inputs)
        expected = torch.autograd.grad(reference, grad_inputs, grad)
        for actual, baseline in zip((reference, *expected), (fused, *fused_grads)):
            assert (actual.float() - baseline.float()).norm() <= 0.02 * baseline.float().norm()
        if packed:
            torch.testing.assert_close(state, fused_state, rtol=0.02, atol=0.02)
        cache = _StubCache()
        scope = OpReplayScopeConfig(apply_modules=["gdn"], cache_ops=["fsdp_turbo.chunk_gdn_core_fwd.default"])
        context_fn = build_op_replay_context_fn(root, [scope], False, cache)
        backend = import_module("fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc")
        kernel = Mock(wraps=backend._flash_gdn_fwd)
        monkeypatch.setattr(backend, "_flash_gdn_fwd", kernel)
        normalize = Mock(wraps=norm.l2norm_fwd)
        monkeypatch.setattr(norm, "l2norm_fwd", normalize)
        output, final_state = checkpoint(root["gdn"], *inputs, use_reentrant=False, context_fn=context_fn)
        cached = list(cache.store.values())
        assert len(cached) == 4
        assert cached[0].shape == v.shape and cached[2].shape == g.shape
        assert cached[1].numel() == (state.numel() if packed else 0)
        assert cached[3].numel() == g.numel() * 64
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        if packed:
            torch.testing.assert_close(final_state, state, rtol=0, atol=0)
        else:
            assert final_state is None
        for actual, baseline in zip(torch.autograd.grad(output, grad_inputs, grad), expected):
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        kernel.assert_called_once()
        assert normalize.call_count == 4
        assert not cache.store

    def _make(self, save_rng=True):
        cache = _StubCache()
        scope = OpReplayScope(cache_ops={torch.ops.aten.mm.default}, save_rng=save_rng, name="s")
        controller = OpReplayController([scope], cache)
        caching, replaying = controller.make_context_fn()()
        return cache, scope, controller, caching, replaying

    def test_route_recorded_and_compute_skipped(self):
        cache, scope, controller, caching, replaying = self._make()
        a, b = torch.randn(4, 4), torch.randn(4, 4)
        with caching, controller.replay_zone(scope):
            out_fwd = torch.mm(a, b)
        assert len(cache.store) == 1

        a2, b2 = torch.randn(4, 4), torch.randn(4, 4)
        with replaying, controller.replay_zone(scope):
            out_rep = torch.mm(a2, b2)
        assert torch.equal(out_rep, out_fwd)
        assert not torch.equal(out_rep, torch.mm(a2, b2))

    def test_ignored_ops_pass_through(self):
        cache, scope, controller, caching, _ = self._make()
        with caching, controller.replay_zone(scope):
            torch.randn(2, 2).detach()
        assert len(cache.store) == 0

    def test_replay_restores_post_op_rng(self):
        cache, scope, controller, caching, replaying = self._make(save_rng=True)
        torch.manual_seed(42)
        with caching, controller.replay_zone(scope):
            torch.mm(torch.randn(2, 2), torch.randn(2, 2))
        r_fwd = torch.randn(3)

        torch.manual_seed(42)
        with replaying, controller.replay_zone(scope):
            torch.mm(torch.randn(2, 2), torch.randn(2, 2))
        r_rep = torch.randn(3)
        assert torch.equal(r_fwd, r_rep)

    def test_miss_falls_back_to_recompute(self):
        cache, scope, controller, caching, replaying = self._make()
        a, b = torch.randn(2, 2), torch.randn(2, 2)
        with caching, controller.replay_zone(scope):
            torch.mm(a, b)
        cache.store.clear()  # simulate mid-step clear(): handle orphaned

        a2, b2 = torch.randn(2, 2), torch.randn(2, 2)
        with pytest.warns(RuntimeWarning, match="cache miss"):
            with replaying, controller.replay_zone(scope):
                out = torch.mm(a2, b2)
        assert torch.equal(out, torch.mm(a2, b2))  # recomputed ground truth
