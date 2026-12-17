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

"""UAM capture, offload, recompute and resource-lifetime tests."""

# pylint: disable=redefined-outer-name,cell-var-from-loop

from __future__ import annotations

import copy
import weakref
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from fsdp_turbo.fsdp_turbo_config import (
    FSDPTurboConfig,
    MemoryConfig,
    SwapActivationPlanConfig,
    load_config_from_yaml,
)
from fsdp_turbo.memory.unified_activation_memory import (
    ActivationState,
    ActivationStrategy,
    UnifiedActivationConfig,
    UnifiedActivationManager,
)
from fsdp_turbo.memory.unified_activation_memory.activation.offload import d2h_fifo as fifo_module
from fsdp_turbo.memory.unified_activation_memory.activation.offload import host as host_module
from fsdp_turbo.memory.unified_activation_memory.activation.offload.buffer import PinnedSegmentPool
from fsdp_turbo.memory.unified_activation_memory.activation.offload.d2h_fifo import D2HFifo
from fsdp_turbo.memory.unified_activation_memory.activation.offload.host import (
    HostOffloadRuntime,
    LayerDedupSlot,
    UnifiedActivationOffloadHost,
    discard_layer_dedup_group,
)
from fsdp_turbo.memory.unified_activation_memory.config import ActivationRule
from fsdp_turbo.memory.unified_activation_memory.utils import classifier as classifier_module
from fsdp_turbo.memory.unified_activation_memory.utils.classifier import (
    is_dtensor_local_state,
    is_model_state,
    is_plain_tensor,
)
from fsdp_turbo.memory.unified_activation_memory.utils.enums import DiscardTiming, TensorRole
from fsdp_turbo.memory.unified_activation_memory.utils.state import ActivationUnavailable


@pytest.fixture
def host_runtime():
    """Provide an open Host runtime for direct strategy tests."""
    runtime = HostOffloadRuntime.create(16 * 1024**2, 1024**2)
    runtime.begin_cycle()
    yield runtime
    runtime.seal_cycle()
    runtime.close()
    HostOffloadRuntime.shutdown()


def _device() -> torch.device:
    """Use the current accelerator when available, otherwise CPU."""
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


def _host_activation(runtime, *tensors, allow_pageable=True):
    """Create a sealed Host activation through the real append path."""
    activation = UnifiedActivationOffloadHost(
        "layers.0.mlp", host_runtime=runtime, allow_pageable_offload=allow_pageable
    )
    for tensor in tensors:
        activation.append(tensor, TensorRole.SAVED)
    activation.seal()
    return activation


class _Block(nn.Module):
    """Small residual block with real normalization and MLP saved tensors."""

    def __init__(self, hidden_size=16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size), nn.GELU(), nn.Linear(2 * hidden_size, hidden_size)
        )

    def forward(self, hidden_states):
        return hidden_states + self.mlp(self.norm(hidden_states))


class _Model(nn.Module):
    """Model with stable layer paths and an optional forward failure."""

    def __init__(self, hidden_size=16, num_layers=2, fail_at=None):
        super().__init__()
        self.embed = nn.Linear(hidden_size, hidden_size)
        self.layers = nn.ModuleList([_Block(hidden_size) for _ in range(num_layers)])
        self.head = nn.Linear(hidden_size, hidden_size)
        self.fail_at = fail_at

    def forward(self, inputs):
        hidden_states = self.embed(inputs)
        for index, layer in enumerate(self.layers):
            if self.fail_at is not None and index == self.fail_at:
                raise RuntimeError("forward failure")
            hidden_states = layer(hidden_states)
        return self.head(hidden_states)


_HOST_POOL = {"host_pinned_max_bytes": 16 * 1024**2, "host_segment_bytes": 1024**2}


class _CheckpointLayer(nn.Sequential):
    def forward(self, value, *, views=None):
        if views is not None:
            assert views[0] is value and views[1].stride() == tuple(reversed(value.stride()))
            value = (value + views[1].t()).index_select(0, views[2])
        hidden = self[0](value)
        before = hidden.square()
        result = self[3](self[2](self[1](hidden)))
        return result + before + hidden.sin()


def _checkpoint_layer():
    return _CheckpointLayer(nn.LayerNorm(16), nn.Linear(16, 32), nn.Dropout(0.25), nn.Linear(32, 16))


@pytest.fixture
def make_manager():
    with ExitStack() as cleanup:

        def create(model, *rules, context=None, classifier=None, **options):
            defaults = dict(
                default_strategy=ActivationStrategy.OFFLOAD_HOST,
                layer_patterns=("*",),
                keep_last_layer=1,
                **_HOST_POOL,
            )
            manager = UnifiedActivationManager(
                UnifiedActivationConfig(rules=rules, **(defaults | options)),
                model=model,
                classifier=classifier,
                recompute_context=context,
            )
            cleanup.callback(manager.close)
            return manager

        yield create


def _checkpoint_backward(model, value, *, amp=False, **kwargs):
    torch.manual_seed(19)
    with torch.autocast(_device().type, dtype=torch.bfloat16, enabled=amp):
        output = model(value, **kwargs)
    output.square().mean().backward()
    return output.detach(), [parameter.grad.detach().clone() for parameter in model.parameters()]


KEEP, OFFLOAD, RECOMPUTE = ActivationStrategy.KEEP, ActivationStrategy.OFFLOAD_HOST, ActivationStrategy.RECOMPUTE


class _SkipRegionBlock(nn.Sequential):
    calls = 0

    def forward(self, value):
        self.calls += 1
        output = self[0](value).sin()
        if isinstance(self[1], _SkipRegionBlock):
            for _ in range(2):
                output, repeated, view = self[1](output)
                assert output is repeated
                assert output.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
                output = output + view.t()
        output = self[-1](output).cos()
        return output, output, output.t()


def test_nested_recompute_rules_are_rejected(make_manager):
    rules = (ActivationRule("layers.0.mlp", RECOMPUTE), ActivationRule("layers.0.mlp.0", RECOMPUTE))
    manager = make_manager(None, *rules, layer_patterns=("layers.*",))
    with pytest.raises(ValueError, match="recompute regions cannot nest"):
        manager.register_model(_Model().to(_device()))


def test_classifier_injection_controls_capture(make_manager):
    model = _Model().to(_device())
    manager = make_manager(
        model, classifier=lambda tensor, module: True, layer_patterns=("layers.*",), keep_last_layer=0
    )
    output = model(torch.randn(2, 4, 16, device=_device()))
    assert not manager.plan.activations
    passthrough = manager.hooks[1]._pack(output)
    assert passthrough.grad_fn is None and passthrough.data_ptr() == output.data_ptr()
    output.square().mean().backward()


def test_failed_forward_aborts_execution(make_manager):
    model = _Model(fail_at=1).to(_device())
    manager = make_manager(model, layer_patterns=("layers.*",), keep_last_layer=0)
    with pytest.raises(RuntimeError, match="forward failure"):
        model(torch.randn(2, 4, 16, device=_device()))
    assert not manager.plan.activations
    model.fail_at = None
    _checkpoint_backward(model, torch.randn(2, 4, 16, device=_device()))
    assert not manager.plan.activations


@pytest.mark.parametrize(
    "inner_strategy,leaf_recompute", [(KEEP, False), (RECOMPUTE, False), (OFFLOAD, False), (OFFLOAD, True)]
)
def test_offload_nesting_matches_baseline(make_manager, monkeypatch, inner_strategy, leaf_recompute):
    model = _Model().to(_device())
    inputs = torch.randn(2, 4, 16, device=_device())
    expected = _checkpoint_backward(copy.deepcopy(model), inputs)
    prefetch = Mock()
    monkeypatch.setattr(host_module.LayerDedupBatch, "prefetch", prefetch)
    rules = [ActivationRule("layers.1", OFFLOAD), ActivationRule("layers.1.mlp", inner_strategy)]
    if leaf_recompute:
        rules.append(ActivationRule("layers.1.mlp.1", RECOMPUTE))
    manager = make_manager(
        model, *rules, default_strategy=KEEP, layer_patterns=("layers.*",), keep_last_layer=0, prefetch_distance=0
    )
    assert manager.plan.resolver.get_policy("layers.1.norm").strategy is OFFLOAD
    assert manager.plan.resolver.get_policy("layers.1.mlp.0").strategy is inner_strategy
    torch.testing.assert_close(_checkpoint_backward(model, inputs), expected)
    assert not prefetch.called


def test_keep_last_layers_stay_resident(make_manager):
    model = _Model(num_layers=4).to(_device())
    manager = make_manager(
        model,
        ActivationRule("layers.3.mlp", RECOMPUTE),
        layer_patterns=("layers.*",),
        keep_last_layer=2,
        host_chunk_bytes=0,
    )
    output = model(torch.randn(2, 4, 16, device=_device()))
    by_layer = {activation.layer_id for activation in manager.plan.activations}
    assert "layers.1" in by_layer and not by_layer.intersection({"layers.2", "layers.3"})
    assert manager.plan.resolver.get_policy("layers.2.mlp").strategy is KEEP
    assert manager.plan.resolver.get_policy("layers.3.mlp").checkpoint is not None
    assert all(activation.strategy is OFFLOAD for activation in manager.plan.activations)
    output.square().mean().backward()
    for raw, expected in ((True, 1), (False, 0), (2, 2)):
        assert UnifiedActivationConfig(keep_last_layer=raw).keep_last_layer == expected
    assert UnifiedActivationConfig.from_policy_mapping({"config": {"keep_last_layer": 2}}).keep_last_layer == 2
    with pytest.raises(ValueError, match="non-negative"):
        UnifiedActivationConfig(keep_last_layer=-1)


def test_host_async_store_roundtrips(host_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single batch restores mixed views in slot order after prefetch fails."""
    device = _device()
    source = torch.randn(8, 8, device=device)
    sources = (source, torch.randn(3, 5, device=device), source.t(), source.view(torch.uint8))
    activation = _host_activation(host_runtime, *sources)

    assert activation.discard()
    payload = activation._payload
    assert isinstance(payload, LayerDedupSlot)
    if device.type != "cpu":
        assert payload.batch.store_events
        directions = ("d2h", "h2d", "demand_h2d")
        streams = [HostOffloadRuntime.stream(device, direction) for direction in directions]
        assert len({id(stream) for stream in streams}) == 3
        assert all(
            HostOffloadRuntime.stream(device, direction) is stream for direction, stream in zip(directions, streams)
        )

    copy_name = "sync_copy_many" if device.type == "cpu" else "async_copy_many"
    copy_many = getattr(host_module, copy_name)
    calls = 0

    def fail_first_copy(*args, **kwargs):
        nonlocal calls
        assert len(args[0]) == len(args[1]) == 1
        assert args[0][0].is_contiguous()
        assert (
            args[0][0].numel()
            == args[1][0].numel()
            == max(window.slab_offset + window.nbytes for window in payload.batch.windows)
        )
        calls += 1
        if calls == 1:
            raise RuntimeError("prefetch submission failed")
        return copy_many(*args, **kwargs)

    monkeypatch.setattr(host_module, copy_name, fail_first_copy)
    assert not activation.prefetch()
    values = activation.recuperate()
    assert calls == 2
    for value, expected in zip(values, sources):
        assert value.dtype == expected.dtype
        assert value.stride() == expected.stride()
        assert torch.equal(value, expected)
    assert len({value.untyped_storage().data_ptr() for value in values}) == 1
    activation.release()


def test_layer_end_discard_infers_layer_roots(make_manager):
    manager = make_manager(_Model().to(_device()), layer_patterns=())
    assert all(manager.plan.resolver.is_layer_root(f"layers.{index}") for index in (0, 1))
    manager.close()
    flat = nn.Sequential(nn.Linear(16, 16)).to(_device())
    with pytest.warns(UserWarning, match="forward end"):
        manager = make_manager(flat, layer_patterns=())
    manager.close()
    make_manager(flat, layer_patterns=(), discard_timing=DiscardTiming.FORWARD_END)


@pytest.mark.parametrize("strategy,with_output", [(KEEP, False), (RECOMPUTE, False), (RECOMPUTE, True)])
def test_no_host_policy_installs_only_checkpoint(make_manager, strategy, with_output):
    model = _Model().to(_device())
    manager = make_manager(model, ActivationRule("layers.0", strategy, with_output=with_output), default_strategy=KEEP)
    forward, saved, backward = manager.hooks[:3]
    assert not forward._model_hooks and not forward._module_hooks and not backward._module_hooks
    assert (saved._session is not None) == (strategy is RECOMPUTE and with_output)
    assert not manager.plan._completion_handles
    assert bool(manager.hooks[-1]._forward_bindings) == (strategy is RECOMPUTE)
    _checkpoint_backward(model, torch.randn(2, 4, 16, device=_device()))
    assert not manager.plan.activations


@pytest.mark.parametrize("early_stop", [False, True])
@pytest.mark.parametrize("offload_inputs", [False, True])
def test_native_checkpoint_call_rng_and_lifecycle(make_manager, monkeypatch, early_stop, offload_inputs):
    for with_views in (False, True):
        model = _checkpoint_layer().to(_device())
        source = torch.randn(16, 32, device=_device())

        def run(network):
            leaf = source.clone().requires_grad_()
            value = leaf[:, ::2]
            kwargs = {"views": (value, value.t(), torch.arange(16, device=_device()))} if with_views else {}
            result = _checkpoint_backward(network, value, amp=True, **kwargs)
            return result, leaf.grad

        expected = run(copy.deepcopy(model))
        context = Mock(side_effect=nullcontext)
        rule = ActivationRule(
            "**", RECOMPUTE, early_stop=early_stop, offload_inputs=offload_inputs, with_output=offload_inputs
        )
        manager = make_manager(
            model, rule, context=context, discard_timing=DiscardTiming.FORWARD_END, prefetch_distance=0
        )
        manager.register_model(model)
        start = Mock(wraps=manager.plan.registry.start)
        capture = Mock(wraps=manager.hooks[1].checkpoint_inputs)
        monkeypatch.setattr(manager.plan.registry, "start", start)
        monkeypatch.setattr(manager.hooks[1], "checkpoint_inputs", capture)
        torch.testing.assert_close(run(model), expected)
        assert context.call_count == 1
        assert start.call_count == capture.call_count == int(offload_inputs)
        assert bool(manager.plan.pinned_memory_stats()["alloc_count"]) == (offload_inputs and _device().type != "cpu")
        assert not manager.plan.activations and not manager.plan.registry.executions
        manager.close()
        assert "forward" not in model.__dict__


@pytest.mark.parametrize(
    "chunk,distance,floor,timing",
    [
        (0, 0, 0, DiscardTiming.LAYER_END),
        (1024, 1, 0, DiscardTiming.LAYER_END),
        (None, 2, 0, DiscardTiming.LAYER_END),
        (1024, 1, 128 * 1024, DiscardTiming.LAYER_END),
        (1024, 1, 0, DiscardTiming.FORWARD_END),
    ],
)
def test_root_batches_preserve_ordinary_plan_and_prefetch(make_manager, monkeypatch, chunk, distance, floor, timing):
    if _device().type == "cpu":
        pytest.skip("root Host offload requires a device tensor")
    initial = nn.Sequential(*[_checkpoint_layer() for _ in range(3)]).to(_device())
    inputs = torch.randn(2, 4, 16, device=_device())
    records, restored, results = {}, [], []
    store = host_module._store_layer_dedup_plan

    def record(plan, group):
        if chunk == 0:
            assert len(group) == 1
        assert len({item.is_checkpoint_dependency for item in group}) == 1
        kind = "root" if group[0].is_checkpoint_dependency else "ordinary"
        members = [item.module_path for item in group]
        windows = [(item.window.byte_start, item.window.byte_end) for item in plan.sources]
        records[kind].append((members, windows))
        slots = store(plan, group)
        pending = fifo_module._d2h_fifo._pending
        assert len(pending) <= fifo_module.D2H_FIFO_CHUNKS
        for events in slots[0].batch.store_events.values():
            assert all(any(entry.event is event for entry in pending) for event in events)
        return slots

    monkeypatch.setattr(host_module, "_store_layer_dedup_plan", record)
    for enabled in (False, True):
        records = {"ordinary": [], "root": []}
        model = copy.deepcopy(initial)
        rule = ActivationRule(
            "0.1", ActivationStrategy.RECOMPUTE, discard_timing=timing, min_bytes=floor, offload_inputs=enabled
        )
        manager = make_manager(model, rule, host_chunk_bytes=chunk, discard_timing=timing, prefetch_distance=distance)
        restore = manager.plan.restore_saved_tensor

        def record_restore(activation, index):
            if activation.is_checkpoint_dependency:
                restored.append(activation.state)
            return restore(activation, index)

        monkeypatch.setattr(manager.plan, "restore_saved_tensor", record_restore)
        at_layer_exit = []
        handle = model[1].register_forward_hook(lambda *_: at_layer_exit.append(bool(records["root"])))
        result = _checkpoint_backward(model, inputs)
        handle.remove()
        assert bool(records["root"]) == (enabled and floor == 0)
        assert at_layer_exit == [enabled and floor == 0 and timing is DiscardTiming.LAYER_END]
        assert not manager.plan.activations
        results.append((records["ordinary"], result))
        manager.close()
    assert results[0][0] == results[1][0]
    torch.testing.assert_close(results[0][1], results[1][1])
    if floor == 0:
        assert restored and all(
            state is (ActivationState.PREFETCHING if distance else ActivationState.DISCARDED) for state in restored
        )


@pytest.mark.parametrize("phase", ["forward", "replay", "mutation"])
@pytest.mark.parametrize("offload_inputs", [False, True])
def test_checkpoint_failure_restores_capture(make_manager, phase, offload_inputs):
    model = _checkpoint_layer().to(_device())
    original, calls = model.forward, []

    def failing(value):
        calls.append(True)
        if (phase == "forward" and len(calls) == 1) or (phase == "replay" and len(calls) == 2):
            raise RuntimeError("region failed")
        return original(value)

    model.forward = failing
    manager = make_manager(
        model,
        ActivationRule("**", ActivationStrategy.RECOMPUTE, offload_inputs=offload_inputs),
        discard_timing=DiscardTiming.FORWARD_END,
    )
    leaf = torch.randn(2, 16, device=_device(), requires_grad=True)
    with pytest.raises(RuntimeError, match="region failed|modified"):
        value = model(leaf)
        if phase == "mutation":
            with torch.no_grad():
                leaf.add_(1)
        value.sum().backward()
    assert not manager.hooks[0]._in_checkpoint_forward.get()
    assert not manager.plan._module_stack and manager.plan.registry.current is None


def test_checkpoint_registration_propagates_failure(make_manager, monkeypatch):
    model = nn.Sequential(_checkpoint_layer(), _checkpoint_layer())
    manager = make_manager(None, ActivationRule("0", ActivationStrategy.RECOMPUTE))
    install = manager.hooks[-1].add_module
    error = RuntimeError("installation failed")

    def failing(module, path):
        if path == "1":
            raise error
        return install(module, path)

    monkeypatch.setattr(manager.hooks[-1], "add_module", failing)
    with pytest.raises(RuntimeError) as failure:
        manager.register_model(model)
    assert failure.value is error
    assert "forward" in model[0].__dict__ and manager.hooks[1]._session is not None
    manager.close()
    assert all(not item._forward_pre_hooks and not item._forward_hooks for item in model.modules())
    assert "forward" not in model[0].__dict__ and manager.hooks[1]._session is None


@pytest.mark.parametrize("options", [{"offload_inputs": "true"}, {"with_output": "false"}])
def test_checkpoint_options_reject_invalid_values(options):
    policy = {"recompute": {"config": options, "apply_modules": {"0": {}}}}
    with pytest.raises((TypeError, ValueError), match="boolean"):
        UnifiedActivationConfig.from_policy_mapping(policy)


@pytest.mark.parametrize(
    "consumer,with_output,early_stop",
    [
        (KEEP, False, False),
        (KEEP, True, False),
        (KEEP, True, True),
        (OFFLOAD, False, False),
        (OFFLOAD, True, False),
        (OFFLOAD, True, True),
        (RECOMPUTE, True, False),
        (RECOMPUTE, True, True),
    ],
)
def test_checkpoint_boundary_outputs(consumer, with_output, early_stop):
    class Region(nn.Linear):
        calls = 0

        def forward(self, value):
            self.calls += 1
            result = self.dropout(super().forward(value)).sin()
            return result, result.t(), result

    class Consumer(nn.Module):
        def forward(self, values):
            value, view, repeated = values
            return value.square() + view.pow(3).t() + repeated.sin()

    device = _device()
    initial = nn.Sequential(Region(16, 16), Consumer()).to(device)
    initial[0].dropout = nn.Dropout(0.2)
    results = []
    for enabled in (False, True):
        model = copy.deepcopy(initial)
        rules = []
        if enabled:
            rules = [
                ActivationRule(
                    "0", RECOMPUTE, with_output=with_output, early_stop=early_stop, offload_inputs=early_stop
                ),
                ActivationRule(
                    "1",
                    consumer,
                    with_output=False,
                    early_stop=early_stop if consumer is RECOMPUTE else False,
                    offload_inputs=early_stop if consumer is RECOMPUTE else False,
                ),
            ]
            if early_stop:
                rules.append(ActivationRule("0.dropout", OFFLOAD))
        config = UnifiedActivationConfig(rules=tuple(rules), keep_last_layer=0, layer_patterns=("0", "1"), **_HOST_POOL)
        with closing(UnifiedActivationManager(config, model=model)) as manager:
            torch.manual_seed(37)
            value = torch.randn(8, 16, device=device, requires_grad=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=early_stop):
                output = model(value)
            if enabled:
                assert bool(manager.hooks[1]._live_checkpoint_outputs) == (with_output and consumer is not RECOMPUTE)
            output.square().mean().backward()
            results.append((output.detach(), value.grad, [p.grad for p in model.parameters()]))
            assert model[0].calls == (2 if enabled else 1)
            assert not manager.plan.activations and not manager.plan.registry.executions
            assert not manager.hooks[1]._output_scopes
            assert not manager.hooks[1]._live_checkpoint_outputs
        del output
    torch.testing.assert_close(*results)


def test_output_replay_excludes_collectives_per_region(make_manager):
    model = _Model()
    rule = ActivationRule("layers.0", RECOMPUTE, with_output=True)
    with pytest.raises(ValueError, match="collective"):
        make_manager(None, rule).register_model(model, collective_modules=[model.layers[0].mlp])
    assert "forward" not in model.layers[0].__dict__
    manager = make_manager(None, rule, ActivationRule("layers.1", RECOMPUTE, early_stop=True), default_strategy=KEEP)
    manager.register_model(model, collective_modules=[model.layers[1].mlp])
    assert manager.plan.resolver.get_policy("layers.0").checkpoint.with_output
    assert not manager.plan.resolver.get_policy("layers.1").checkpoint.early_stop


@pytest.mark.parametrize("offload_inputs", [False, True])
def test_adjacent_producer_view_and_root_policy(make_manager, offload_inputs):
    class Consumer(nn.Module):
        def forward(self, value):
            view = value.t()[:, 1:]
            return view.square() + view.detach() * view

    model = nn.Sequential(nn.Sigmoid(), nn.Tanh(), Consumer()).to(_device())
    value = torch.randn(4, 8, requires_grad=True, device=_device())
    expected = torch.autograd.grad(model(value).sum(), value)[0]
    first = ActivationRule("0", RECOMPUTE, with_output=True)
    second = ActivationRule("1", RECOMPUTE, with_output=True, offload_inputs=offload_inputs)
    manager = make_manager(model, first, second, default_strategy=KEEP, keep_last_layer=0)
    loss = model(value).sum()
    outputs = manager.hooks[1]._live_checkpoint_outputs
    assert len(outputs) == 1  # Only the non-checkpoint consumer needs an output replay.
    assert bool(manager.plan.pinned_memory_stats()["alloc_count"]) == (offload_inputs and _device().type != "cpu")
    loss.backward()
    torch.testing.assert_close(value.grad, expected)
    assert not outputs


@pytest.mark.parametrize("with_output", [False, True])
def test_checkpoint_output_policy_and_graph_lifetime(with_output):
    config = UnifiedActivationConfig.from_policy_mapping(
        {
            "recompute": {
                "config": {"with_output": not with_output},
                "apply_modules": {"0": {"with_output": with_output}},
            }
        }
    )
    assert config.rules[0].with_output is with_output
    default = UnifiedActivationConfig.from_policy_mapping({"recompute": {"apply_modules": {"0": {}}}})
    assert not default.rules[0].with_output
    model = nn.Sequential(nn.Sigmoid(), nn.Linear(16, 16)).to(_device())
    with closing(UnifiedActivationManager(config, model=model)) as manager:
        output_refs, stores = [], []

        def record(module, args, output):
            output_refs.append(weakref.ref(output))
            stores.extend(weakref.ref(store) for store in manager.hooks[1]._live_checkpoint_outputs)

        handle = model[0].register_forward_hook(record)
        result = model(torch.randn(8, 16, device=_device(), requires_grad=True))
        assert (output_refs[0]() is None) is with_output
        result.sum().backward()
        handle.remove()
        assert all(store() is None for store in stores)


@pytest.mark.parametrize("chain", [(RECOMPUTE, OFFLOAD), (OFFLOAD, RECOMPUTE, OFFLOAD), (RECOMPUTE, KEEP)])
@pytest.mark.parametrize("early_stop", [False, True])
def test_skipregion_gradients_rng_aliases_and_offload_plans(monkeypatch, chain, early_stop):
    device = _device()
    initial = nn.Sequential(_SkipRegionBlock(nn.Linear(16, 16), nn.Dropout(0.2)))
    for _ in range(2):
        initial[0] = _SkipRegionBlock(nn.Linear(16, 16), initial[0], nn.Dropout(0.2))
    networks = [copy.deepcopy(initial).to(device) for _ in range(2)]
    plans, results = [], []
    store = host_module._store_layer_dedup_plan

    def record(plan, group):
        if not group[0].is_checkpoint_dependency:
            members = [activation.module_path for activation in group]
            windows = [(source.window.byte_start, source.window.byte_end) for source in plan.sources]
            plans[-1].append((members, windows))
        return store(plan, group)

    monkeypatch.setattr(host_module, "_store_layer_dedup_plan", record)
    options = {"early_stop": early_stop, "offload_inputs": early_stop, "with_output": not early_stop}
    for model, enable_recompute in zip(networks, (False, True)):
        policies = chain if enable_recompute else tuple(KEEP if policy is RECOMPUTE else policy for policy in chain)
        rules = tuple(
            ActivationRule("0" + ".1" * index, policy, **(options if policy is RECOMPUTE else {}))
            for index, policy in enumerate(policies)
        )
        config = UnifiedActivationConfig(
            rules=rules,
            keep_last_layer=0,
            layer_patterns=("0",),
            host_chunk_bytes=None if early_stop else 0,
            **_HOST_POOL,
        )
        plans.append([])
        results.append([])
        with closing(UnifiedActivationManager(config, model=model)) as manager:
            for tokens in (8, 12, 8):
                model.zero_grad(set_to_none=True)
                torch.manual_seed(700 + tokens)
                value = torch.randn(tokens, 16, device=device, requires_grad=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=early_stop):
                    output = model(value)[0]
                output.square().mean().backward()
                results[-1].append((output.detach(), value.grad, [p.grad for p in model.parameters()]))
                assert not manager.plan.activations and not manager.plan.registry.executions
            for path, module in model.named_modules():
                if path and manager.plan.resolver.get_policy(path).skipregion == path:
                    assert module.calls == networks[0].get_submodule(path).calls
            assert plans[-1] or OFFLOAD not in policies or device.type == "cpu"
    torch.testing.assert_close(results[0], results[1])
    assert plans[0] == plans[1]


def test_layer_dedup_discards_layer_group(host_runtime):
    base = torch.randn(8, 16, device=_device())
    sources = (base.t(), base[:, 2:6], torch.randn(16, 8, device=_device()).t())
    activations = [_host_activation(host_runtime, source) for source in sources]
    assert discard_layer_dedup_group(activations, "layers.0") == [True] * len(activations)
    batch = activations[0]._payload.batch
    assert all(activation._payload.batch is batch for activation in activations)
    assert len(batch.windows) == 2
    values = [activation.recuperate()[0] for activation in activations]
    assert len({value.untyped_storage().data_ptr() for value in values}) == 1
    for value, source, activation in zip(values, sources, activations):
        torch.testing.assert_close(value, source)
        assert value.stride() == source.stride()
        activation.release()


@pytest.mark.parametrize("allow_pageable", [True, False])
def test_host_pin_failure_uses_grouped_pageable_fallback(
    host_runtime,
    monkeypatch: pytest.MonkeyPatch,
    allow_pageable: bool,
) -> None:
    """A grouped slab uses pageable memory or keeps the group resident."""
    device = _device()
    base = torch.randn(8, 8, device=device)
    source = base.t()
    activation = _host_activation(host_runtime, source, allow_pageable=allow_pageable)
    original = torch.empty

    def fail_pinned(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("pin_memory"):
            raise ActivationUnavailable("pinned allocation failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinned)
    assert discard_layer_dedup_group([activation], "layers.0") == [allow_pageable]
    if allow_pageable:
        values = activation.recuperate()
        assert values[0].shape == source.shape
        assert values[0].stride() == source.stride()
        assert torch.allclose(values[0], source)
    else:
        assert activation.state is ActivationState.RESIDENT
    activation.release()


@pytest.mark.parametrize("strategy", ["offload", "recompute"])
def test_min_bytes_units(strategy: str) -> None:
    """Use MB for bare integers and honor explicit units in defaults and overrides."""
    modules = {"a": {}, "b": {"min_bytes": "512 Bytes"}, "c": {"min_bytes": "1 KB"}, "d": {"min_bytes": 1}}
    policy = {strategy: {"config": {"min_bytes": "1 MB"}, "apply_modules": modules}}
    config = UnifiedActivationConfig.from_policy_mapping(policy)
    assert [rule.min_bytes for rule in config.rules] == [1024**2, 512, 1024, 1024**2]
    modules["b"]["min_bytes"] = "1 B"
    with pytest.raises(ValueError, match="min_bytes"):
        UnifiedActivationConfig.from_policy_mapping(policy)


def test_host_chunk_bytes_modes(tmp_path: Path) -> None:
    """Policies accept size strings or integer MB; the Python API uses bytes."""
    assert UnifiedActivationConfig().host_chunk_bytes == 16 * 1024**2
    assert UnifiedActivationConfig.from_policy_mapping({}).host_chunk_bytes == 16 * 1024**2
    assert UnifiedActivationConfig.from_policy_mapping({"config": {"host": {}}}).host_chunk_bytes == 16 * 1024**2
    assert UnifiedActivationConfig(host_chunk_bytes=1024).host_chunk_bytes == 1024
    for raw, expected in (
        (0, 0),
        (16, 16 * 1024**2),
        ("512 Bytes", 512),
        ("16 KB", 16 * 1024),
        ("16 MB", 16 * 1024**2),
        ("1 GB", 1024**3),
        ("0 MB", 0),
        ("max", None),
        (None, None),
    ):
        config = UnifiedActivationConfig.from_policy_mapping({"config": {"host": {"chunk_bytes": raw}}})
        assert config.host_chunk_bytes == expected
    path = tmp_path / "uam.yaml"
    path.write_text(
        'memory:\n  uam_plan:\n    config:\n      host:\n        chunk_bytes: "256 MB"\n'
        "    keep:\n      apply_modules: {'**': {}}\n",
        encoding="utf-8",
    )
    assert UnifiedActivationConfig.load_from_yaml(path).host_chunk_bytes == 256 * 1024**2
    loaded = load_config_from_yaml(str(path))
    assert loaded.memory.uam and loaded.memory.uam_plan is not None
    for raw in (True, -1, 1.5, "16", "-1 MB", "1.5 MB", "16 B"):
        with pytest.raises(ValueError, match=r"config.host.chunk_bytes.*MB"):
            UnifiedActivationConfig.from_policy_mapping({"config": {"host": {"chunk_bytes": raw}}})


class CopyEvent:
    def __init__(self):
        self.completed = False

    def query(self):
        return self.completed

    def synchronize(self):
        self.completed = True


@pytest.fixture
def pinned_allocator(monkeypatch):
    """Provide aligned CPU buffers while retaining real tensor/view semantics."""
    allocate = torch.empty
    calls = []

    def empty(size, *args, **kwargs):
        if kwargs.pop("pin_memory", False):
            calls.append(size)
            buffer = allocate(size + 511, *args, **kwargs)
            offset = (-buffer.data_ptr()) % 512
            return buffer[offset : offset + size]
        return allocate(size, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return calls


def test_segments_rewind_only_after_logical_release_and_copy(pinned_allocator):
    pool = PinnedSegmentPool(max_bytes=2048, segment_bytes=1024)
    pool.begin_cycle()
    early = pool.acquire(128)
    pointer = early.tensor.data_ptr()
    early.release()
    next_allocation = pool.acquire(128)
    assert next_allocation.tensor.data_ptr() == pointer + 512
    next_allocation.release()
    pool.seal_cycle()
    pool.begin_cycle()
    first = pool.acquire(600)
    first.tensor.fill_(13)
    second = pool.acquire(600)
    second.tensor.fill_(29)
    first_pointer, second_pointer = first.tensor.data_ptr(), second.tensor.data_ptr()
    pool.seal_cycle()
    event = CopyEvent()
    first.release((event,))
    with pytest.raises(RuntimeError, match="released"):
        _ = first.tensor
    event.query = Mock(side_effect=RuntimeError("event query failed"))
    second.release()

    pool.begin_cycle()
    reused = pool.acquire(600)
    assert reused.tensor.data_ptr() == second_pointer
    assert pool.stats()["pending_count"] == 1
    pool.seal_cycle()
    reused.release()
    event.completed = True
    event.query = lambda: event.completed
    pool.begin_cycle()
    again = pool.acquire(600)
    assert again.tensor.data_ptr() == first_pointer
    assert pinned_allocator == [1024, 1024]
    pool.seal_cycle()
    again.release()
    pool.close()


def test_oversized_rounds_backing_and_reuses_larger_capacity(pinned_allocator):
    pool = PinnedSegmentPool(max_bytes=4096, segment_bytes=512)
    pool.begin_cycle()
    allocation = pool.acquire(2500)
    pointer = allocation.tensor.data_ptr()
    assert pinned_allocator == [4096]
    assert pool.stats()["owned_bytes"] == 4096
    pool.seal_cycle()
    allocation.release()
    pool.begin_cycle()
    # A small request must not consume the reusable oversized segment.
    with pytest.raises(ActivationUnavailable, match="budget"):
        pool.acquire(128)
    allocation = pool.acquire(3000)
    assert allocation.tensor.data_ptr() == pointer
    assert pinned_allocator == [4096]
    pool.seal_cycle()
    allocation.release()
    pool.close()


def test_budget_and_cycle_guard_preserve_old_payload(pinned_allocator):
    pool = PinnedSegmentPool(max_bytes=2048, segment_bytes=1024)
    pool.begin_cycle()
    allocation = pool.acquire(600)
    allocation.tensor.fill_(47)
    with pytest.raises(ActivationUnavailable, match="budget"):
        pool.acquire(2500)
    assert pool.stats()["budget_denied_count"] == 1
    assert pool.stats()["max_request_bytes"] == 2500
    assert pool.stats()["active_bytes"] == 1024
    pool.seal_cycle()
    with pytest.raises(RuntimeError, match="live allocations"):
        pool.begin_cycle()
    assert torch.all(allocation.tensor == 47)
    allocation.release()
    pool.close()


def test_failed_copy_reuses_segment_only_after_recovery_event(pinned_allocator, monkeypatch):
    pool = PinnedSegmentPool(max_bytes=1024, segment_bytes=1024)
    runtime = HostOffloadRuntime(pool)
    pool.begin_cycle()
    activation = _host_activation(runtime, torch.arange(64, dtype=torch.float32), allow_pageable=False)
    event = CopyEvent()
    event.record = lambda stream: None
    stream = object()

    def fail_after_submit(device, pairs, pending, started):
        started.append((device, stream))
        raise RuntimeError("copy submission failed")

    monkeypatch.setattr(host_module, "_copy_into", fail_after_submit)
    monkeypatch.setattr(torch, "Event", lambda **kwargs: event)
    with pytest.raises(RuntimeError, match="copy submission failed"):
        activation.discard()
    pool.seal_cycle()
    runtime.begin_cycle()
    with pytest.raises(ActivationUnavailable, match="budget"):
        pool.acquire(128)
    event.completed = True
    allocation = pool.acquire(128)
    pool.seal_cycle()
    allocation.release()
    runtime.close()


def test_d2h_fifo_keeps_sources_when_release_or_close_fails():
    fifo, source, event = D2HFifo(), torch.ones(1), CopyEvent()
    stream = Mock()
    stream.wait_event.side_effect = RuntimeError("wait failed")
    for _ in range(fifo.limit):
        fifo.retire([source], event, stream)
    assert len(fifo._pending) == fifo.limit
    with pytest.raises(RuntimeError, match="wait failed"):
        fifo.retire([source], event, stream)
    assert len(fifo._pending) == fifo.limit + 1
    with pytest.raises(RuntimeError, match="wait failed"):
        fifo.release_all()
    assert len(fifo._pending) == fifo.limit + 1
    stream.wait_event.side_effect = None
    fifo.release_all()
    assert not fifo._pending
    event.synchronize = Mock(side_effect=RuntimeError("event synchronization failed"))
    fifo.retire([source], event, stream)
    with pytest.raises(RuntimeError, match="event synchronization failed"):
        fifo.clear()
    assert len(fifo._pending) == 1


POLICY = {
    "uam_plan": {
        "offload": {
            "config": {"backend": "cpu"},
            "apply_modules": {"**": {}},
        },
        "recompute": {"apply_modules": {"layers.0": {}}},
    },
}


def _uam_config(**kwargs) -> FSDPTurboConfig:
    return FSDPTurboConfig(memory=MemoryConfig(**kwargs))


def test_pinned_pool_configuration():
    defaults = UnifiedActivationConfig.from_policy_mapping(_uam_config(uam=True, uam_plan=POLICY).memory.uam_plan)
    assert (defaults.host_pinned_max_bytes, defaults.host_segment_bytes) == (64 * 1024**3, 4 * 1024**3)
    for settings, expected in (
        ({"max_bytes": 8192, "segment_bytes": 1024}, (8 * 1024**3, 1024**3)),
        ({"max_bytes": 8192}, (8 * 1024**3, 4 * 1024**3)),
        ({"segment_bytes": 1024}, (64 * 1024**3, 1024**3)),
        ({"max_bytes": "8 GB", "segment_bytes": "1024 MB"}, (8 * 1024**3, 1024**3)),
        ({"max_bytes": "256 KB", "segment_bytes": "4096 Bytes"}, (256 * 1024, 4096)),
    ):
        policy = {**POLICY, "config": {"host": {"pinned_pool": settings}}}
        original = copy.deepcopy(policy)
        config = _uam_config(uam=True, uam_plan=policy)
        parsed = UnifiedActivationConfig.from_policy_mapping(config.memory.uam_plan)
        assert (parsed.host_pinned_max_bytes, parsed.host_segment_bytes) == expected
        assert policy == original


def test_pinned_pool_rejects_invalid_values():
    for settings in (
        {"host_pinned_max_bytes": 0},
        {"host_pinned_max_bytes": True},
        {"host_segment_bytes": "1 GB"},
        {"host_segment_bytes": 0},
        {"host_segment_bytes": 2, "host_pinned_max_bytes": 1},
    ):
        with pytest.raises(ValueError, match="pinned_pool"):
            UnifiedActivationConfig(**settings)
    for settings in (
        {"segment_bytes": 0},
        {"segment_bytes": True},
        {"max_bytes": 0},
        {"max_bytes": "8 TB"},
        {"max_bytes": "1.5 GB"},
        {"max_bytes": "1 GB", "segment_bytes": "2 GB"},
    ):
        with pytest.raises(ValueError, match="pinned_pool"):
            UnifiedActivationConfig.from_policy_mapping({**POLICY, "config": {"host": {"pinned_pool": settings}}})
    with pytest.raises(ValueError, match="max_bytes is required"):
        UnifiedActivationConfig.from_policy_mapping(
            {**POLICY, "config": {"host": {"pinned_pool": {"max_bytes": None}}}}
        )


@pytest.mark.parametrize("enabled,plan,expected", [(None, None, False), (None, POLICY, True), (False, None, False)])
def test_uam_enablement(enabled, plan, expected):
    config = _uam_config(uam=enabled, uam_plan=plan)
    assert config.memory.uam is expected and config.memory.uam_plan == plan


def test_invalid_uam_enablement():
    for options, error in (
        ({"uam": True}, "must be a mapping"),
        ({"uam": True, "uam_plan": []}, "must be a mapping"),
        ({"uam": False, "uam_plan": POLICY}, "cannot be set"),
        ({"uam": "yes", "uam_plan": POLICY}, "must be a boolean"),
    ):
        with pytest.raises(ValueError, match=error):
            _uam_config(**options)


def test_uam_rejects_recompute_and_swap_activation():
    for options in (
        {"recompute": True},
        {
            "swap_activation": True,
            "swap_activation_plan": SwapActivationPlanConfig(apply_modules=["layers.{*}"]),
        },
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            _uam_config(uam=True, uam_plan=POLICY, **options)


def test_fsdpturbo_applies_uam():
    """The engine wiring builds UAM from memory.uam_plan."""
    from fsdp_turbo.fsdp_turbo import FSDPTurbo

    config = _uam_config(uam_plan=POLICY)
    model = _Model()
    turbo = object.__new__(FSDPTurbo)
    torch.nn.Module.__init__(turbo)  # pylint: disable=unnecessary-dunder-call
    turbo.config = config
    turbo.model = model
    turbo.uam = None
    turbo.apply_uam_modules()
    assert turbo.uam is not None
    try:
        assert turbo.uam.plan.resolver.get_policy("layers.0").checkpoint is not None
    finally:
        turbo.uam.close()


def test_only_dense_tensors_are_copied_by_storage():
    assert is_plain_tensor(torch.zeros(2, 2))
    assert not is_plain_tensor(nn.Parameter(torch.zeros(2, 2)))


class _FakeDTensor:
    def __init__(self, local):
        self._local = local

    def to_local(self):
        return self._local


@pytest.mark.parametrize("dtensor_type", [_FakeDTensor, None], ids=["dtensor", "no_dtensor"])
def test_dtensor_local_shard_classification(monkeypatch, dtensor_type):
    base = torch.zeros(8)
    shard = base[2:6]
    module = Mock(spec=["parameters", "buffers"])
    module.parameters.return_value = (_FakeDTensor(base),)
    module.buffers.return_value = ()
    monkeypatch.setattr(classifier_module, "_dtensor_type", lambda: dtensor_type)
    expected = dtensor_type is not None
    assert is_dtensor_local_state(shard, module) is expected
    assert is_model_state(shard, module) is expected
