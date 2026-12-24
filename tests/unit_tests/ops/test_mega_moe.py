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

"""Host-only mathematical, configuration and runtime-lifecycle contracts."""

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional

from fsdp_turbo.distributed.expert_parallel.mega_moe import MegaMoeLayerSpec, create_mega_moe_runtime, run_mega_moe
from fsdp_turbo.distributed.expert_parallel.expert_parallel import get_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.mega_moe.runtime import EagerMegaMoeRuntime, NpuMegaMoeRuntime
from fsdp_turbo.fsdp_turbo_config import (
    DataConfig,
    DistributedConfig,
    EPPlanConfig,
    FSDPTurboConfig,
    MemoryConfig,
    TrainRunConfig,
    load_config_from_yaml,
)
from fsdp_turbo.models.deepseek.deepseek_v41 import layers as native_model
from fsdp_turbo.ops.mega_moe.mega_moe_eager import mega_moe_eager as routed_experts_reference


def make_inputs(dtype=torch.float64, hidden_size=4, intermediate_size=3):
    torch.manual_seed(37)
    hidden = torch.randn(3, hidden_size, dtype=dtype, requires_grad=True)
    gate_up = (torch.randn(3, 2 * intermediate_size, hidden_size, dtype=dtype) / 3).requires_grad_()
    down = (torch.randn(3, hidden_size, intermediate_size, dtype=dtype) / 3).requires_grad_()
    weights = torch.rand(3, 2, dtype=dtype, requires_grad=True)
    ids = torch.tensor([[0, 2], [2, 0], [0, 2]])  # expert 1 is empty
    return hidden, ids, weights, gate_up, down


@pytest.mark.parametrize("swiglu_limit", [0.0, 0.7])
def test_reference_matches_native_expert_outputs_and_gradients(swiglu_limit):
    hidden, ids, weights, gate_up, down = make_inputs(torch.float32)
    native = native_model.DeepSeekV41Experts(3, 4, 3, swiglu_limit=swiglu_limit)
    with torch.no_grad():
        native.gate_up_proj.copy_(gate_up)
        native.down_proj.copy_(down)
    reference, counts = routed_experts_reference(hidden, ids, weights, gate_up, down, act_betas=swiglu_limit or None)
    original = native(hidden, ids, weights)
    torch.testing.assert_close(reference, original, rtol=0, atol=0)
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(original, (hidden, weights, native.gate_up_proj, native.down_proj), grad)
    actual = torch.autograd.grad(reference, (hidden, weights, gate_up, down), grad)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result, target, rtol=0, atol=0)
    assert counts.tolist() == [3, 0, 3]
    assert torch.count_nonzero(actual[2][1]) == 0
    assert torch.count_nonzero(actual[3][1]) == 0


def test_clip_boundary_and_negative_gate_are_not_symmetric():
    hidden = torch.eye(4, dtype=torch.float64, requires_grad=True)
    gate = torch.tensor([-3.0, 2.0, 3.0, 1.0], dtype=torch.float64)
    up = torch.tensor([1.0, -2.0, 2.0, 3.0], dtype=torch.float64)
    first = torch.cat((gate[:, None], up[:, None]), dim=1).T.unsqueeze(0).requires_grad_()
    down = torch.ones(1, 4, 1, dtype=torch.float64, requires_grad=True)
    weights = torch.ones(4, 1, dtype=torch.float64, requires_grad=True)
    y, _ = routed_experts_reference(
        hidden,
        torch.zeros(4, 1, dtype=torch.int64),
        weights,
        first,
        down,
        act_betas=2.0,
    )
    y.sum().backward()
    assert first.grad[0, 0, 0] != 0  # negative gate remains unclamped
    assert first.grad[0, 0, 1] != 0  # exact upper boundary retains derivative
    assert first.grad[0, 0, 2] == 0
    assert first.grad[0, 1, 1] != 0 and first.grad[0, 1, 2] != 0
    assert first.grad[0, 1, 3] == 0


class SituAndMul:
    """Duck-typed stand-in matching the models' SituAndMul attribute surface."""

    def __init__(self, beta: float = 4.0, linear_beta: float = 25.0):
        self.beta = beta
        self.linear_beta = linear_beta


def make_situ_expert(act_fn=None, k_major: bool = False, limit: float | None = None):
    expert = torch.nn.Module()
    expert.gate_up_proj = torch.nn.Parameter(torch.empty(4, 8, 6) if k_major else torch.empty(4, 6, 8))
    expert.down_proj = torch.nn.Parameter(torch.empty(4, 3, 8) if k_major else torch.empty(4, 8, 3))
    expert.top_k = 2
    if act_fn is not None:
        expert.act_fn = act_fn
    if limit is not None:
        expert.limit = limit
    return expert


@pytest.mark.parametrize("act_betas", [(4.0, 25.0), (4.0, 0.0)])
def test_reference_matches_situ_outputs_and_gradients(act_betas):
    hidden, ids, weights, gate_up, down = make_inputs(torch.float64)
    reference, counts = routed_experts_reference(
        hidden, ids, weights, gate_up, down, activation="situglu", act_betas=act_betas
    )
    beta_gate, beta_up = act_betas
    output = hidden * 0
    for expert in range(3):
        rows, slots = torch.where(ids == expert)
        gate, up = functional.linear(hidden[rows], gate_up[expert]).chunk(2, dim=-1)
        gate = beta_gate * torch.tanh(gate / beta_gate) * torch.sigmoid(gate)
        if beta_up:
            up = beta_up * torch.tanh(up / beta_up)
        output = output.index_add(0, rows, functional.linear(gate * up * weights[rows, slots, None], down[expert]))
    torch.testing.assert_close(reference, output, rtol=0, atol=0)
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(output, (hidden, weights, gate_up, down), grad)
    actual = torch.autograd.grad(reference, (hidden, weights, gate_up, down), grad)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result, target, rtol=0, atol=0)
    assert counts.tolist() == [3, 0, 3]


@pytest.mark.parametrize("k_major", [False, True])
def test_layer_spec_detects_situ_activation_and_layout(k_major):
    from fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher import _get_mega_moe_layer_spec

    spec = _get_mega_moe_layer_spec(make_situ_expert(SituAndMul(), k_major=k_major), None, 2, False)
    assert spec.activation == "situglu" and spec.act_betas == (4.0, 25.0)
    assert spec.k_major_weights is k_major
    assert (spec.hidden_size, spec.intermediate_size, spec.local_experts) == (8, 3, 2)
    linear = _get_mega_moe_layer_spec(make_situ_expert(SituAndMul(linear_beta=0.0)), None, 2, False)
    assert linear.activation == "situglu" and linear.act_betas == (4.0, 0.0) and not linear.k_major_weights


@pytest.mark.parametrize("k_major", [False, True])
def test_layer_spec_derives_square_gate_up_dimensions(k_major):
    from fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher import _get_mega_moe_layer_spec

    # With 2*I == H the gate_up pack is square; only the down orientation identifies the layout.
    expert = torch.nn.Module()
    expert.gate_up_proj = torch.nn.Parameter(torch.empty(4, 6, 6))
    expert.down_proj = torch.nn.Parameter(torch.empty(4, 3, 6) if k_major else torch.empty(4, 6, 3))
    expert.top_k = 2
    expert.act_fn = torch.nn.functional.silu
    spec = _get_mega_moe_layer_spec(expert, None, 2, False)
    assert (spec.hidden_size, spec.intermediate_size, spec.local_experts) == (6, 3, 2)
    assert spec.k_major_weights is k_major


def test_layer_spec_keeps_silu_and_rejects_other_activations():
    from fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher import _get_mega_moe_layer_spec

    spec = _get_mega_moe_layer_spec(make_situ_expert(torch.nn.functional.silu), None, 2, False)
    assert spec.activation == "swiglu" and spec.act_betas is None and not spec.k_major_weights
    limited = _get_mega_moe_layer_spec(make_situ_expert(torch.nn.functional.silu, limit=7.0), None, 2, False)
    assert limited.activation == "swiglu" and limited.act_betas == 7.0
    with pytest.raises(ValueError, match="SiLU/SwiGLU or SiTU-GLU"):
        _get_mega_moe_layer_spec(make_situ_expert(torch.nn.functional.gelu), None, 2, False)
    with pytest.raises(ValueError, match="positive beta"):
        _get_mega_moe_layer_spec(make_situ_expert(SituAndMul(beta=0.0)), None, 2, False)
    # A stale SwiGLU limit on a SiTU module is simply not consulted.
    ignored = _get_mega_moe_layer_spec(make_situ_expert(SituAndMul(), limit=7.0), None, 2, False)
    assert ignored.activation == "situglu" and ignored.act_betas == (4.0, 25.0)


def test_run_mega_moe_transposes_k_major_weights_for_the_kernel():
    runtime = EagerMegaMoeRuntime(
        (MegaMoeLayerSpec(4, 3, 3, 8, 2, activation="situglu", act_betas=(4.0, 25.0), k_major_weights=True),),
        None,
    )
    hidden, ids, weights, _, _ = make_inputs(torch.float32)
    gate_up = (torch.randn(3, 4, 6) / 3).requires_grad_()
    down = (torch.randn(3, 3, 4) / 3).requires_grad_()
    with patch(
        "fsdp_turbo.distributed.expert_parallel.mega_moe.runtime.mega_moe",
        Mock(return_value=(torch.zeros(3, 4), torch.zeros(3, dtype=torch.int32))),
    ) as compute:
        run_mega_moe(runtime, 0, hidden, ids, weights, gate_up, down)
        sent_gate_up, sent_down = compute.call_args.args[3:5]
        assert compute.call_args.kwargs["activation"] == "situglu"
        assert compute.call_args.kwargs["act_betas"] == (4.0, 25.0)
    for sent, source in ((sent_gate_up, gate_up), (sent_down, down)):
        assert sent.shape == (source.shape[0], *reversed(source.shape[-2:])) and sent.is_contiguous()
        torch.testing.assert_close(sent, source.transpose(1, 2).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_adapter_casts_and_weight_snapshots_preserve_backward(dtype, noncontiguous):
    hidden, ids, weights, first, second = make_inputs(dtype)
    if noncontiguous:
        first, second = (value.mT.contiguous().mT.detach().requires_grad_() for value in (first, second))
    runtime = create_mega_moe_runtime(
        (MegaMoeLayerSpec(4, 3, 3, 8, 2, act_betas=0.7),),
        None,
        device_type="cpu",
        endpoint="tcp://127.0.0.1:28997",
    )
    with patch.object(runtime, "forward", wraps=runtime.forward) as forward:
        result, counts = run_mega_moe(runtime, 0, hidden, ids, weights, first, second)
        torch.testing.assert_close(forward.call_args.args[3], weights.bfloat16(), rtol=0, atol=0)
        saved_first, saved_second = forward.call_args.args[4:6]
        for saved, source in ((saved_first, first), (saved_second, second)):
            assert saved.is_contiguous() and saved.data_ptr() != source.data_ptr()
            torch.testing.assert_close(saved, source.bfloat16(), rtol=0, atol=0)
    assert result.dtype == torch.bfloat16 and counts.tolist() == [3, 0, 3]
    # Saved weights must survive an overwrite of their source parameters.
    with torch.no_grad():
        first.zero_()
        second.zero_()
    result.float().sum().backward()
    for tensor in (hidden, weights, first, second):
        assert tensor.grad.dtype == dtype and torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(hidden.grad) > 0
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        run_mega_moe(runtime, 0, hidden, ids, weights, first, second)


def make_config(*, expert_parallel_size=2, data=None, run=None, **overrides):
    options = {
        "apply_modules": ["layers.{*}.experts"],
        "dispatcher": "mega_moe",
        "mega_moe_endpoint": "tcp://127.0.0.1:28997",
    }
    options.update(overrides)
    return FSDPTurboConfig(
        data=data if data is not None else DataConfig(max_seq_length=128),
        run=run if run is not None else TrainRunConfig(),
        distributed=DistributedConfig(expert_parallel_size=expert_parallel_size, ep_plan=EPPlanConfig(**options)),
    )


@pytest.mark.parametrize("expert_parallel_size,valid", [(1, False), (2, True), (1024, True), (1025, False)])
def test_mega_moe_ep_bounds(monkeypatch, expert_parallel_size, valid):
    monkeypatch.setenv("WORLD_SIZE", str(expert_parallel_size))
    if valid:
        config = make_config(expert_parallel_size=expert_parallel_size)
        assert config.distributed.expert_parallel_size == expert_parallel_size
    else:
        with pytest.raises(ValueError, match="MegaMOE.*EP size 2..1024"):
            make_config(expert_parallel_size=expert_parallel_size)


def test_token_capacity_is_not_inferred_from_unsplit_batch():
    # Model-side chunking can reduce expert inputs below the full batch size.
    make_config(data=DataConfig(batch_size=8, max_seq_length=4096))


@pytest.mark.parametrize(
    "values",
    [
        {"mega_moe_endpoint": "tcp://auto:1023"},
        {"mega_moe_endpoint": "tcp://[::1]:29742"},
        {"mega_moe_endpoint": "tcp://localhost:29742"},
    ],
)
def test_invalid_config_rejected(values):
    with pytest.raises(ValueError):
        make_config(**values)


def test_npu_optional_dependency_error_without_device_queries():
    with (
        patch.dict(sys.modules, {"deep_ep_experimental.megamoe": None}),
        pytest.raises(RuntimeError, match="DEEPEP_BUILD_MEGAMOE=ON"),
    ):
        NpuMegaMoeRuntime((), object(), "tcp://127.0.0.1:28997")


@pytest.fixture(name="mock_npu_backend")
def _mock_npu_backend(monkeypatch):
    """Keep the native opaque autograd boundary; mock only device resources."""
    events = []
    import importlib

    from fsdp_turbo.ops.mega_moe.mega_moe_ascendc import mega_moe_ascendc

    semantic_module = importlib.import_module("fsdp_turbo.ops.mega_moe.mega_moe")
    original_dispatch = semantic_module.dispatch_op

    def dispatch(name, *args, **kwargs):
        if kwargs.get('buffer') is not None:
            return mega_moe_ascendc(*args, **kwargs)
        return original_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(semantic_module, "dispatch_op", dispatch)

    class TrainBridge(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, ids, probabilities, first, second):
            output, counts = routed_experts_reference(hidden, ids, probabilities, first, second, act_betas=10.0)
            ctx.save_for_backward(hidden, ids, probabilities, first, second, counts)
            ctx.mark_non_differentiable(counts)
            return output.bfloat16(), counts

        @staticmethod
        def backward(ctx, gradient, count_gradient):
            hidden, ids, probabilities, first, second, _ = ctx.saved_tensors
            with torch.enable_grad():
                values = [value.detach().requires_grad_() for value in (hidden, probabilities, first, second)]
                output, _ = routed_experts_reference(values[0], ids, *values[1:], act_betas=10.0)
                gradients = torch.autograd.grad(output, values, gradient)
            return gradients[0], None, *gradients[1:]

    class Buffer:
        def __init__(self, group, **options):
            self.num_max_tokens_per_rank = options["num_max_tokens_per_rank"]
            self.max_recv_tokens = options["max_recv_tokens"]
            self.dispatch_rebuilder = None
            events.append(("window", group, options, os.environ["DEEPEP_SHMEM_ENDPOINT"]))

        def destroy(self):
            events.append("close")

    def compute(output, first, second, buffer, *, cumulative_local_expert_recv_stats, activation, activation_clamp):
        events.append(("native", tuple(buffer.x.shape)))
        assert activation == "swiglu" and activation_clamp == 10.0
        result, counts = TrainBridge.apply(buffer.x, buffer.topk_idx, buffer.topk_weights, first, second)
        output.copy_(result)
        cumulative_local_expert_recv_stats.add_(counts)

    monkeypatch.setitem(
        sys.modules,
        "deep_ep_experimental.megamoe",
        SimpleNamespace(SymmBuffer=Buffer, bf16_mega_moe=compute),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda peers, count, group=None: peers.__setitem__(slice(None), [count] * len(peers)),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "hccl")
    monkeypatch.setattr(torch.distributed, "new_group", lambda **kw: "control")
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda group: events.append(("destroy", group)))

    def unexpected_control(*args, **kwargs):
        raise AssertionError("Adapter must delegate stream and window ordering to DeepEP")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected_control)
    monkeypatch.setattr(torch.accelerator, "current_stream", unexpected_control, raising=False)
    with patch.dict(os.environ):
        os.environ.pop("DEEPEP_SHMEM_ENDPOINT", None)
        yield events


@pytest.fixture(name="mock_npu_runtime")
def _mock_npu_runtime(mock_npu_backend):
    specs = (MegaMoeLayerSpec(4, 3, 3, 8, 2, act_betas=10.0),) * 2
    runtime = NpuMegaMoeRuntime(specs, object(), "tcp://127.0.0.1:28997")
    return runtime, mock_npu_backend


def test_npu_runtime_lifecycle_with_auto_endpoint(mock_npu_backend, monkeypatch):
    # Import the NPU leaf to register the adapter in CPU-only test environments.

    events = mock_npu_backend
    group = object()
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4 if group is None else 2)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [2, 3])
    plan = make_config(mega_moe_endpoint=None).distributed.ep_plan
    specs = (MegaMoeLayerSpec(256, 256, 3, 8, 2, act_betas=10.0),) * 2
    with (
        patch("socket.socket") as socket_factory,
        patch("torch.distributed.broadcast_object_list") as broadcast,
    ):
        socket_factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 0)
        runtime = create_mega_moe_runtime(specs, group, device_type="npu", endpoint=plan.mega_moe_endpoint)
    assert isinstance(runtime, NpuMegaMoeRuntime)
    broadcast.assert_called_once_with(["127.0.0.1", None], src=2, group=group)

    inputs = make_inputs(torch.bfloat16, 256, 256)
    first, _ = runtime.forward(0, *inputs)
    second, _ = runtime.forward(1, *inputs)
    created = next(event for event in events if isinstance(event, tuple) and event[0] == "window")
    assert created[1] == "control" and created[3] == "tcp://127.0.0.1:29744"
    assert created[2]["mma_type"] == "bf16xbf16"
    assert created[2]["need_grad"] is True
    assert created[2]["gmm1_save_type"] == "bf16" and created[2]["save_dispatched_x"] is True
    assert runtime.buffer.x is runtime.buffer.topk_idx is runtime.buffer.topk_weights is None
    assert "DEEPEP_SHMEM_ENDPOINT" not in os.environ
    third, _ = runtime.forward(0, *inputs)
    (first.float().sum() + second.float().sum() + third.float().sum()).backward()
    for value in inputs:
        if value.requires_grad:
            assert value.grad is not None and torch.isfinite(value.grad).all()
    # NPU execution keeps the first collective token count fixed.
    values = (
        torch.randn(5, 256, dtype=torch.bfloat16, requires_grad=True),
        torch.tensor([[0, 2]] * 5, dtype=torch.int32),
        torch.ones(5, 2, dtype=torch.bfloat16, requires_grad=True),
        inputs[3],
        inputs[4],
    )
    with pytest.raises(ValueError, match="fixed token count"):
        runtime.forward(0, *values)
    runtime.close()
    runtime.close()
    assert len([event for event in events if isinstance(event, tuple) and event[0] == "window"]) == 1
    assert events[-2:] == ["close", ("destroy", "control")]
    assert "DEEPEP_SHMEM_ENDPOINT" not in os.environ


def test_npu_constructor_failure_restores_bootstrap_endpoint(mock_npu_runtime):
    runtime, events = mock_npu_runtime

    def fail(group, **options):
        assert os.environ["DEEPEP_SHMEM_ENDPOINT"] == runtime.endpoint
        raise RuntimeError("constructor failed")

    runtime.buffer_type = fail
    with pytest.raises(RuntimeError, match="constructor failed"):
        runtime.forward(0, *make_inputs(torch.bfloat16))
    assert "DEEPEP_SHMEM_ENDPOINT" not in os.environ
    assert runtime.buffer is None
    runtime.close()
    assert events[-1] == ("destroy", "control")


def test_redispatch_skips_backward_state_without_gradients(mock_npu_runtime):
    runtime, _ = mock_npu_runtime
    runtime.redispatch = True
    inputs = make_inputs(torch.bfloat16)
    with (
        patch.object(runtime, "_prepare_redispatch") as prepare,
        patch("fsdp_turbo.distributed.expert_parallel.mega_moe.runtime._RedispatchCall") as snapshot,
    ):
        with torch.no_grad():
            output, _ = runtime.forward(0, *inputs)
        assert not output.requires_grad
        prepare.assert_not_called()
        snapshot.assert_not_called()
        # Even a frozen rank participates in the training group's metadata collective.
        runtime.forward(0, *(value.detach() for value in inputs))
        prepare.assert_called_once()
        snapshot.assert_not_called()
        runtime.forward(0, *inputs)
        snapshot.assert_called_once()
    assert runtime.buffer.dispatch_rebuilder is None
    runtime.close()


def test_npu_compute_failure_releases_owner_input_references(mock_npu_runtime, monkeypatch):
    runtime, _ = mock_npu_runtime
    runtime.redispatch = True
    monkeypatch.setattr(runtime, "_prepare_redispatch", Mock())
    monkeypatch.setattr(
        sys.modules["deep_ep_experimental.megamoe"], "bf16_mega_moe", Mock(side_effect=RuntimeError("compute failed"))
    )
    with pytest.raises(RuntimeError, match="compute failed"):
        runtime.forward(0, *make_inputs(torch.bfloat16))
    assert runtime.buffer.x is runtime.buffer.topk_idx is runtime.buffer.topk_weights is None
    assert runtime.buffer.dispatch_rebuilder is None
    runtime.close()


def test_npu_compute_receives_selected_activation(mock_npu_runtime, monkeypatch):
    runtime, _ = mock_npu_runtime
    runtime.specs = (MegaMoeLayerSpec(4, 3, 3, 8, 2, activation="situglu", act_betas=(4.0, 25.0)),)
    capture = Mock()
    monkeypatch.setattr(sys.modules["deep_ep_experimental.megamoe"], "bf16_mega_moe", capture)
    runtime.forward(0, *make_inputs(torch.bfloat16))
    assert capture.call_args.kwargs["activation"] == "situglu"
    assert capture.call_args.kwargs["activation_clamp"] == (4.0, 25.0)
    runtime.close()


def test_npu_factory_rejects_mixed_layouts_before_resources():
    first = MegaMoeLayerSpec(256, 256, 2, 128, 2)
    second = MegaMoeLayerSpec(512, 256, 2, 128, 2)
    with (
        patch('torch.distributed.get_world_size', return_value=2),
        patch('fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.NpuMegaMoeRuntime') as factory,
    ):
        with pytest.raises(ValueError, match='same expert layout'):
            create_mega_moe_runtime((first, second), object(), device_type='npu', endpoint='tcp://127.0.0.1:29801')
        factory.assert_not_called()
    mixed = (first, MegaMoeLayerSpec(256, 256, 2, 128, 2, activation='situglu', act_betas=(4.0, 25.0)))
    with (
        patch('torch.distributed.get_world_size', return_value=2),
        patch('fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.NpuMegaMoeRuntime') as factory,
    ):
        with pytest.raises(ValueError, match='same expert layout'):
            create_mega_moe_runtime(mixed, object(), device_type='npu', endpoint='tcp://127.0.0.1:29801')
        factory.assert_not_called()


@pytest.mark.parametrize("fixed_router", [False, True])
@pytest.mark.parametrize("tokens", [1, 48, 49, 8192])
def test_npu_shape_capacity_covers_routes_without_host_reads(mock_npu_runtime, monkeypatch, fixed_router, tokens):
    from fsdp_turbo.distributed.expert_parallel.utils import fixed_router_for_debug

    runtime, _ = mock_npu_runtime
    runtime.specs = (MegaMoeLayerSpec(4, 3, 3, 8192, 6, act_betas=10.0, fixed_router=fixed_router),)
    inputs = [
        torch.zeros(tokens, 4, dtype=torch.bfloat16),
        torch.arange(6, dtype=torch.int32).expand(tokens, -1),
        torch.ones(tokens, 6, dtype=torch.bfloat16),
        torch.zeros(3, 6, 4, dtype=torch.bfloat16),
        torch.zeros(3, 4, 3, dtype=torch.bfloat16),
    ]
    if fixed_router:
        inputs[1], inputs[2] = fixed_router_for_debug(inputs[1], inputs[2], 48)
    # All 16 senders using these routes includes maximally skewed real routing.
    required = 16 * int(torch.bincount((inputs[1] // 3).reshape(-1).long(), minlength=16).max())
    with patch("torch.distributed.get_world_size", return_value=16):
        buffer_type = runtime.buffer_type
        capture = Mock(return_value=SimpleNamespace(destroy=Mock()))
        runtime.buffer_type = capture
        monkeypatch.setattr(sys.modules["deep_ep_experimental.megamoe"], "bf16_mega_moe", Mock())
        with (
            torch.no_grad(),
            patch.object(
                torch.Tensor,
                "item",
                side_effect=AssertionError("Unexpected host scalar read"),
            ),
        ):
            runtime.forward(0, *inputs)
        capacity = capture.call_args.kwargs['max_recv_tokens']
        assert capacity >= required and capacity % 128 == 0
        if tokens == 8192:
            assert capacity == (49280 if fixed_router else 393216)
        runtime.buffer_type = buffer_type
        runtime.close()


def test_ep_balance_rejected_for_mega_moe():
    with pytest.raises(ValueError, match="EP balance only supports"):
        make_config(enable_ep_balance=True)


def test_padding_skip_rejected_for_mega_moe(monkeypatch):
    monkeypatch.setenv("SKIP_MOE_PAD_TOKENS", "1")
    with pytest.raises(ValueError, match="SKIP_MOE_PAD_TOKENS"):
        make_config()
    monkeypatch.setenv("SKIP_MOE_PAD_TOKENS", "0")
    make_config()


@pytest.mark.parametrize('weight_name', ['gate_up_proj', 'down_proj'])
@pytest.mark.parametrize('dimensions', [2, 4])
def test_ep_rejects_non_3d_expert_weights_before_resources_or_sharding(weight_name, dimensions):
    import fsdp_turbo.distributed.expert_parallel.expert_parallel as ep

    model = torch.nn.Module()
    with torch.device('meta'):
        model.experts = native_model.DeepSeekV41Experts(8, 256, 256)
    weight = getattr(model.experts, weight_name)
    malformed = weight.flatten(0, 1) if dimensions == 2 else weight.unsqueeze(0)
    setattr(model.experts, weight_name, torch.nn.Parameter(malformed))
    plan = make_config(apply_modules=['experts']).distributed.ep_plan
    mesh = SimpleNamespace(device_type='cpu', get_group=lambda: None)
    with (
        patch('torch.distributed.get_rank', return_value=0),
        patch('torch.distributed.get_world_size', return_value=2),
        patch('fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.create_mega_moe_runtime') as create,
        patch.object(ep, 'distribute_experts_module') as distribute,
    ):
        with pytest.raises(ValueError, match=f'3D {weight_name} weights') as error:
            ep.expert_parallelize_modules(model, mesh, plan)
        assert str(tuple(malformed.shape)) in str(error.value)
        create.assert_not_called()
        distribute.assert_not_called()


@pytest.mark.parametrize(
    "dispatcher,quant_attr",
    [("mega_moe", None), ("mega_moe", "config"), ("mega_moe", "_quant_config"), ("all2all", "_quant_config")],
)
def test_ep_assembly_preserves_layer_specs_and_other_dispatchers(dispatcher, quant_attr):
    from dataclasses import asdict

    import fsdp_turbo.distributed.expert_parallel.expert_parallel as ep

    model = torch.nn.Module()
    with torch.device("meta"):
        model.layers = torch.nn.ModuleList(
            native_model.MoE(
                0,
                native_model.ModelArgs(
                    dim=256,
                    moe_inter_dim=256,
                    n_routed_experts=8,
                    n_activated_experts=topk,
                ),
            )
            for topk in (2, 6)
        )
    quant = SimpleNamespace(dispatch_preprocess_fn=None)
    if quant_attr:
        if quant_attr == "config":
            quant.get_key_dtype = lambda key: torch.float8_e4m3fn
        experts = model.layers[1].experts
        setattr(experts, quant_attr, quant)
        experts.experts_forward = Mock()
    plan = make_config(dispatcher=dispatcher, enable_ep_balance=dispatcher == "all2all").distributed.ep_plan
    before = asdict(plan)
    mesh = SimpleNamespace(device_type="cpu", get_group=lambda: None)
    with (
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.get_world_size", return_value=2),
        patch.object(ep, "initialize_ep_balance") as balance,
        patch.object(ep, "distribute_experts_module") as distribute,
        patch.object(ep, "get_experts_forward_fn", wraps=ep.get_experts_forward_fn) as select_forward,
    ):
        if dispatcher == "mega_moe" and quant_attr:
            with pytest.raises(ValueError, match="quantized expert"):
                ep.expert_parallelize_modules(model, mesh, plan)
            distribute.assert_not_called()
            assert not hasattr(model, "_mega_moe_runtime")
            assert not hasattr(model.layers[0].experts, "_mega_moe_forward")
            assert quant.dispatch_preprocess_fn is None
            return
        assert ep.expert_parallelize_modules(model, mesh, plan) is model
    assert distribute.call_count == select_forward.call_count == 2 and asdict(plan) == before
    assert [call.kwargs["module"] for call in select_forward.call_args_list] == [
        layer.experts for layer in model.layers
    ]
    if dispatcher == "all2all":
        assert not hasattr(model, "_mega_moe_runtime")
        assert quant.dispatch_preprocess_fn is ep.dispatch_preprocess
        assert balance.call_count == 2
        for layer in model.layers:
            assert layer.experts.local_expert_indices == [4, 5, 6, 7]
            assert layer.experts.expert_ids_per_ep_rank.tolist() == [0, 1, 2, 3] * 2
            assert getattr(layer.experts, ep.DISPATCH_SPLIT_POLICY_ATTR).enabled == plan.reuse_dispatch_splits
        return
    balance.assert_not_called()
    runtime = model._mega_moe_runtime
    assert [spec.topk for spec in runtime.specs] == [2, 6]
    assert all(spec.fixed_router == plan.fixed_router for spec in runtime.specs)
    with patch.object(runtime, "forward", return_value=(torch.zeros(1, 256), None)) as forward:
        for index, layer in enumerate(model.layers):
            assert not hasattr(layer.experts, "_mega_moe_runtime")
            assert not hasattr(layer.experts, "_mega_moe_layer")
            assert not hasattr(layer.experts, ep.DISPATCH_SPLIT_POLICY_ATTR)
            assert layer.experts.num_global_experts == 8 and layer.experts.expert_ids_per_ep_rank is None
            topk = runtime.specs[index].topk
            layer.experts(torch.ones(1, 256), torch.arange(topk).unsqueeze(0), torch.ones(1, topk))
            assert forward.call_args.args[0] == index
    runtime.close()


@pytest.mark.parametrize(
    "dispatcher,chunk_size,expected_chunks", [("mega_moe", 0, [8]), ("mega_moe", 3, [3, 3, 2]), ("chunkmoe", 0, [])]
)
def test_shared_expert_schedule_matches_plain_model(monkeypatch, dispatcher, chunk_size, expected_chunks):
    import fsdp_turbo.distributed.expert_parallel.expert_parallel as ep

    monkeypatch.setattr("fsdp_turbo.distributed.expert_parallel.utils.EP_BINCOUNT_DISPATCH", True)
    torch.manual_seed(43)
    args = native_model.ModelArgs(dim=8, moe_inter_dim=8, n_routed_experts=4, n_activated_experts=2)
    model = torch.nn.Module()
    plain = native_model.MoE(0, args).float()
    overlap = native_model.SharedExpertOverlapMoE(0, args).float()
    model.layers = torch.nn.ModuleList([plain, overlap])
    for param in plain.parameters():
        torch.nn.init.normal_(param, std=0.2)
    overlap.load_state_dict(plain.state_dict())
    plan = make_config(dispatcher=dispatcher, use_fused_ops=False, moe_chunk_size=2).distributed.ep_plan
    mesh = SimpleNamespace(device_type="cpu", get_group=lambda: None)
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch.object(ep, "distribute_experts_module"),
    ):
        ep.expert_parallelize_modules(model, mesh, plan)
    x = torch.randn(2, 4, 8, requires_grad=True)
    inputs = []
    hook = overlap.shared_experts.register_forward_pre_hook(lambda _, args: inputs.append(args[0].shape[0]))
    actual = overlap(x, shared_expert_chunk_size=chunk_size)
    hook.remove()
    assert inputs == expected_chunks
    expected = plain(x, shared_expert_chunk_size=chunk_size)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    dx = x.grad
    x.grad = None
    expected.sum().backward()
    torch.testing.assert_close(dx, x.grad)
    for left, right in zip(overlap.parameters(), plain.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    if dispatcher == "mega_moe":
        model._mega_moe_runtime.close()


@pytest.mark.parametrize(
    "owner,attribute,topk",
    [
        ("gate", "topk", 2),
        ("router", "top_k", 2),
        ("block", "n_activated_experts", 2),
        ("expert", "top_k", 2),
        *[("gate", "topk", value) for value in (None, 0, True, 1.5, 5)],
    ],
)
def test_mega_moe_model_topk_metadata(owner, attribute, topk):
    from fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher import (
        _get_mega_moe_topk,
    )

    expert = torch.nn.Module()
    expert.gate_up_proj = torch.nn.Parameter(torch.empty(4, 2, 1))
    parent = torch.nn.Module()
    parent.experts = expert
    if owner in ("gate", "router"):
        setattr(parent, owner, SimpleNamespace(**{attribute: topk}))
    else:
        setattr(parent if owner == "block" else expert, attribute, topk)
    if topk is not None and (isinstance(topk, int) and not isinstance(topk, bool)) and 0 < topk <= 4:
        assert _get_mega_moe_topk(expert, parent) == topk
    else:
        with pytest.raises(ValueError, match="top-k"):
            _get_mega_moe_topk(expert, parent)


@pytest.mark.parametrize("early_stop", [True, False])
def test_checkpoint_replay_and_sequential_microbatches(mock_npu_runtime, early_stop):
    from torch.utils.checkpoint import set_checkpoint_early_stop

    from fsdp_turbo.memory.recompute.recompute import recompute_wrapper

    runtime, events = mock_npu_runtime
    calls = []

    def layer_forward(*inputs):
        calls.append(1)
        first = runtime.forward(0, *inputs)[0]
        second = runtime.forward(1, first, *inputs[1:])[0]
        return second

    wrapped = recompute_wrapper(layer_forward)
    for _ in range(2):
        inputs = make_inputs(torch.bfloat16)
        baseline_inputs = [value.detach().clone().requires_grad_(value.requires_grad) for value in inputs]
        baseline = layer_forward(*baseline_inputs)
        baseline.float().sum().backward()
        baseline_grads = [value.grad for value in baseline_inputs if value.requires_grad]
        calls.clear()
        with set_checkpoint_early_stop(early_stop):
            result = wrapped(*inputs)
        result.float().sum().backward()
        assert len(calls) == 2
        torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        for actual, expected in zip([value.grad for value in inputs if value.requires_grad], baseline_grads):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # No hotpath operation may drain a prefetch stream or enter HCCL barrier.
    assert "device-sync" not in events and "barrier" not in events
    runtime.close()


def test_queued_forwards_match_sequential_gradients(mock_npu_runtime):
    runtime, _ = mock_npu_runtime
    inputs = [make_inputs(torch.bfloat16) for _ in range(3)]
    expected = []
    for values in inputs:
        baseline = [value.detach().clone().requires_grad_(value.requires_grad) for value in values]
        output, counts = runtime.forward(0, *baseline)
        output.sum().backward()
        expected.append((output.detach(), counts, [value.grad for value in baseline if value.requires_grad]))
    queued = [runtime.forward(0, *values) for values in inputs]
    for index in reversed(range(len(queued))):
        output, counts = queued[index]
        output.sum().backward()
        baseline_output, baseline_counts, baseline_grads = expected[index]
        torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
        assert torch.equal(counts, baseline_counts)
        for value, gradient in zip([value for value in inputs[index] if value.requires_grad], baseline_grads):
            torch.testing.assert_close(value.grad, gradient, rtol=0, atol=0)
    runtime.close()


@pytest.mark.parametrize("method_target", [False, True])
def test_turbo_standard_checkpoint_preserves_modules_and_methods(mock_npu_runtime, method_target):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo

    runtime, _ = mock_npu_runtime

    class Layer(torch.nn.Module):
        def forward(self, *inputs):
            return self.experts(*inputs)

        def experts(self, *inputs):
            return runtime.forward(0, *inputs)[0]

    model = torch.nn.Module()
    model.layer = Layer()
    turbo = SimpleNamespace(
        config=SimpleNamespace(
            distributed=SimpleNamespace(ep_plan=SimpleNamespace(dispatcher="mega_moe", mega_moe_redispatch=False)),
            quantization=SimpleNamespace(quantization_plan=SimpleNamespace(_recompute_aware=False)),
            memory=MemoryConfig(
                recompute=True,
                recompute_plan=["layer.experts" if method_target else "layer"],
            ),
        ),
        model=model,
    )
    inputs = make_inputs(torch.bfloat16)
    baseline = [value.detach().clone().requires_grad_(value.requires_grad) for value in inputs]
    expected = model.layer(*baseline)
    expected.sum().backward()
    FSDPTurbo.apply_recompute_modules(turbo)
    result = model.layer(*inputs)
    result.sum().backward()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    for actual, reference in zip(inputs, baseline):
        if actual.requires_grad:
            torch.testing.assert_close(actual.grad, reference.grad, rtol=0, atol=0)
    runtime.close()


@pytest.mark.parametrize(
    "target", ["0", "0.forward", "0.experts", "0.experts.forward", "0.routed", "0.shared", "0.shared_only"]
)
def test_redispatch_only_rejects_actual_routed_replay(mock_npu_runtime, target):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo

    runtime, _ = mock_npu_runtime
    runtime.redispatch = True

    class Experts(torch.nn.Module):
        def forward(self, *inputs):
            return runtime.forward(0, *inputs)[0]

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()
            self.shared = torch.nn.Linear(4, 4, dtype=torch.bfloat16)

        def shared_only(self, hidden):
            return self.shared(hidden)

        def routed(self, *inputs):
            return self.experts(*inputs)

        def forward(self, *inputs):
            return self.routed(*inputs) + self.shared_only(inputs[0])

    config = FSDPTurboConfig(
        data=DataConfig(max_seq_length=128),
        memory=MemoryConfig(recompute=True, recompute_plan=[target]),
        distributed=DistributedConfig(
            expert_parallel_size=2,
            ep_plan=EPPlanConfig(dispatcher="mega_moe", mega_moe_redispatch=True, apply_modules=["0.experts"]),
        ),
    )
    turbo = SimpleNamespace(model=torch.nn.Sequential(Block()), config=config)
    FSDPTurbo.apply_recompute_modules(turbo)
    inputs = make_inputs(torch.bfloat16)
    with patch.object(runtime, "_prepare_redispatch") as prepare:
        output = turbo.model[0](*inputs)
        if target in ("0.shared", "0.shared_only"):
            output.sum().backward()
            assert inputs[0].grad is not None and turbo.model[0].shared.weight.grad is not None
        else:
            with pytest.raises(RuntimeError, match="memory.recompute_plan.*mega_moe_redispatch"):
                output.sum().backward()
        prepare.assert_called_once()
    runtime.close()


def test_runtime_creation_respects_explicit_target_device(mock_npu_backend):
    """Resource creation is independent of the math operator cache."""
    spec = MegaMoeLayerSpec(256, 256, 2, 128, 2)
    cpu = create_mega_moe_runtime((spec,), None, device_type="cpu", endpoint="tcp://127.0.0.1:29801")
    npu = create_mega_moe_runtime((spec,), object(), device_type="npu", endpoint="tcp://127.0.0.1:29801")
    next_cpu = create_mega_moe_runtime((spec,), None, device_type="cpu", endpoint="tcp://127.0.0.1:29801")

    assert isinstance(cpu, EagerMegaMoeRuntime) and isinstance(next_cpu, EagerMegaMoeRuntime)
    assert isinstance(npu, NpuMegaMoeRuntime)
    cpu.close()
    npu.close()
    next_cpu.close()


def test_npu_runtime_reads_current_backend_without_dispatch(mock_npu_backend):
    from fsdp_turbo.ops import registry

    specs = (MegaMoeLayerSpec(256, 256, 2, 128, 2),)
    with patch.object(registry, "_OPS_BACKEND_CONFIG", None), patch.object(registry, "_CALLABLE_CACHE", {}):
        for options, expected in (
            ({"mega_moe": "eager"}, EagerMegaMoeRuntime),
            ({}, NpuMegaMoeRuntime),
            ({"mega_moe": "ascendc"}, NpuMegaMoeRuntime),
        ):
            registry.set_ops_backend_config(options)
            runtime = create_mega_moe_runtime(specs, object(), device_type="npu", endpoint="tcp://127.0.0.1:29801")
            assert isinstance(runtime, expected) and not registry._CALLABLE_CACHE
            runtime.close()


def test_turbo_uses_yaml_for_eager_layout_on_npu(tmp_path):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.ops import registry

    path = tmp_path / "ops.yaml"
    path.write_text(
        "ops:\n  mega_moe: eager\ndistributed:\n  expert_parallel_size: 2\n"
        "  ep_plan:\n    dispatcher: mega_moe\n    apply_modules: [experts]\n",
        encoding="utf-8",
    )
    model = torch.nn.Module()
    model.topk = 2
    model.experts = native_model.DeepSeekV41Experts(4, 4, 3)
    state = Mock(expert_fully_shard_parallel_size=1)
    state.get_ep_device_mesh.return_value = SimpleNamespace(device_type="npu", get_group=object)
    turbo = SimpleNamespace(model=model, config=load_config_from_yaml(path), parallel_state=state)
    with (
        patch.object(registry, "_OPS_BACKEND_CONFIG", None),
        patch.object(registry, "_CALLABLE_CACHE", {}),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.new_group") as new_group,
        patch("fsdp_turbo.distributed.expert_parallel.expert_parallel.distribute_experts_module"),
        patch("fsdp_turbo.fsdp_turbo.expert_fully_shard_modules", return_value=model),
        patch("fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher._resolve_endpoint") as resolve,
    ):
        registry.set_ops_backend_config(turbo.config.ops)
        FSDPTurbo.apply_ep_modules(turbo)
        assert isinstance(model._mega_moe_runtime, EagerMegaMoeRuntime) and not registry._CALLABLE_CACHE
        new_group.assert_not_called()
        resolve.assert_not_called()
        model._mega_moe_runtime.close()


def test_cpu_backend_mismatch_and_fallback_are_handled_at_dispatch():
    from fsdp_turbo.ops import registry

    specs = (MegaMoeLayerSpec(4, 3, 3, 8, 2),)
    endpoint = "tcp://auto:29742"
    with patch.object(registry, "_OPS_BACKEND_CONFIG", None), patch.object(registry, "_CALLABLE_CACHE", {}):
        registry.set_ops_backend_config({"mega_moe": "ascendc"})
        runtime = create_mega_moe_runtime(specs, None, device_type="cpu", endpoint=endpoint)
        with pytest.raises(RuntimeError, match="Fallback is disabled"):
            run_mega_moe(runtime, 0, *make_inputs(torch.bfloat16))
        runtime.close()
        registry.set_ops_backend_config({"mega_moe": "ascendc", "config": {"enable_fallback": ["mega_moe"]}})
        runtime = create_mega_moe_runtime(specs, None, device_type="cpu", endpoint=endpoint)
        result, counts = run_mega_moe(runtime, 0, *make_inputs(torch.bfloat16))
    assert result.shape == (3, 4) and counts.tolist() == [3, 0, 3]
    runtime.close()


def _eager_distributed_worker(rank, rendezvous):
    from datetime import timedelta

    torch.distributed.init_process_group(
        'gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        generator = torch.Generator().manual_seed(371)
        hidden = torch.randn(5, 4, dtype=torch.float64, generator=generator, requires_grad=True)
        probabilities = torch.rand(5, 2, dtype=torch.float64, generator=generator, requires_grad=True)
        gate_up = torch.randn(4, 6, 4, dtype=torch.float64, generator=generator, requires_grad=True)
        down = torch.randn(4, 4, 3, dtype=torch.float64, generator=generator, requires_grad=True)
        ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2]], dtype=torch.int32)
        expected, expected_counts = routed_experts_reference(hidden, ids, probabilities, gate_up, down)
        expected_grads = torch.autograd.grad(expected.sum(), (hidden, probabilities, gate_up, down))
        rows = slice(0, 2) if rank == 0 else slice(2, 5)
        experts = slice(rank * 2, (rank + 1) * 2)
        local = [
            value[part].detach().clone().requires_grad_()
            for value, part in zip((hidden, probabilities, gate_up, down), (rows, rows, experts, experts))
        ]
        runtime = EagerMegaMoeRuntime((MegaMoeLayerSpec(4, 3, 2, 3, 2),), torch.distributed.group.WORLD)
        actual, counts = runtime.forward(0, local[0], ids[rows], *local[1:])
        actual_grads = torch.autograd.grad(actual.sum(), local)
        torch.testing.assert_close(actual, expected[rows], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(counts, expected_counts[experts])
        for actual_gradient, expected_gradient, part in zip(
            actual_grads, expected_grads, (rows, rows, experts, experts)
        ):
            torch.testing.assert_close(actual_gradient, expected_gradient[part], rtol=1e-10, atol=1e-10)
        runtime.close()
    finally:
        torch.distributed.destroy_process_group()


def test_eager_distributed_variable_lengths_match_global_reference(tmp_path):
    torch.multiprocessing.spawn(_eager_distributed_worker, args=(str(tmp_path / 'gloo_init'),), nprocs=2)


def test_npu_rejects_unequal_ep_token_counts_before_owner_creation(mock_npu_runtime, monkeypatch):
    runtime, events = mock_npu_runtime
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda peers, value, group=None: peers.__setitem__(slice(None), [value, (value[0] + 256, value[1])]),
    )
    with pytest.raises(ValueError, match="equal token counts"):
        runtime.forward(0, *make_inputs(torch.bfloat16))
    assert not any(isinstance(event, tuple) and event[0] == "window" for event in events)
    runtime.close()


def test_npu_rejects_short_tail_with_pending_backward_without_rebuilding_plan(mock_npu_runtime):
    runtime, events = mock_npu_runtime
    values = list(make_inputs(torch.bfloat16))
    first, _ = runtime.forward(0, *values)
    original_buffer = runtime.buffer
    native_calls = [event for event in events if isinstance(event, tuple) and event[0] == "native"]
    tail = [value[:1] for value in values[:3]] + values[3:]
    with pytest.raises(ValueError, match="expected 3, got 1.*equal-sized chunks"):
        runtime.forward(1, *tail)
    assert runtime.buffer is original_buffer
    assert [event for event in events if isinstance(event, tuple) and event[0] == "native"] == native_calls
    assert len([event for event in events if isinstance(event, tuple) and event[0] == "window"]) == 1
    second, _ = runtime.forward(1, *values)
    (first.float().sum() + second.float().sum()).backward()
    for value in values:
        if value.requires_grad:
            assert value.grad is not None and torch.isfinite(value.grad).all()
    runtime.close()


@pytest.mark.parametrize("attribute", ["_mega_moe_runtime", "_moonep_runtime"])
def test_turbo_close_releases_ep_runtime(attribute):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo

    runtime = Mock()
    wrapper = SimpleNamespace(model=SimpleNamespace(**{attribute: runtime}))
    FSDPTurbo.close(wrapper)
    runtime.close.assert_called_once_with()


@pytest.mark.parametrize('layer', [-1, 1, True, 0.5])
@pytest.mark.parametrize('backend', ['cpu', 'npu'])
def test_runtime_rejects_unregistered_layer_before_execution(layer, backend, mock_npu_backend):
    spec = MegaMoeLayerSpec(256, 256, 3, 8, 2)
    runtime = create_mega_moe_runtime(
        (spec,), None if backend == 'cpu' else object(), device_type=backend, endpoint='tcp://127.0.0.1:29801'
    )
    try:
        with pytest.raises(ValueError, match='layer must be an integer'):
            run_mega_moe(runtime, layer, *make_inputs(torch.bfloat16))
        assert not any(isinstance(event, tuple) and event[0] == 'native' for event in mock_npu_backend)
    finally:
        runtime.close()


@pytest.mark.parametrize('backend', ['cpu', 'npu'])
@pytest.mark.parametrize(
    'options',
    [
        {'endpoint': 'invalid'},
        {'endpoint': 'tcp://127.0.0.1:1023'},
        {'endpoint': 'tcp://127.0.0.1:65536'},
        {'endpoint': 'tcp://[::1]:29801'},
        {'endpoint': 'tcp://localhost:29801'},
        {'endpoint': 'tcp://user@127.0.0.1:29801'},
    ],
)
def test_direct_factory_validates_options_before_backend_initialization(backend, options):
    kwargs = {'endpoint': 'tcp://127.0.0.1:29801', **options}
    with patch(
        'fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.EagerMegaMoeRuntime'
        if backend == 'cpu'
        else 'fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.NpuMegaMoeRuntime'
    ) as factory:
        with pytest.raises(ValueError):
            create_mega_moe_runtime((MegaMoeLayerSpec(256, 256, 2, 128, 2),), None, device_type=backend, **kwargs)
        factory.assert_not_called()


@pytest.mark.parametrize(
    'specs',
    [
        (),
        (MegaMoeLayerSpec(0, 256, 2, 128, 2),),
        (MegaMoeLayerSpec(256, 256, -1, 128, 2),),
        (MegaMoeLayerSpec(256, 256, 2, 16385, 2),),
        (MegaMoeLayerSpec(256, 256, 2, 128, True),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, act_betas=float('nan')),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, act_betas=-0.5),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, fixed_router=1),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, activation='situglu'),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, activation='situglu', act_betas=(0.0, 25.0)),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, activation='situglu', act_betas=7.0),),
        (MegaMoeLayerSpec(256, 256, 2, 128, 2, activation='gelu'),),
    ],
)
def test_direct_factory_rejects_invalid_layer_specs(specs):
    with patch('fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.EagerMegaMoeRuntime') as factory:
        with pytest.raises(ValueError):
            create_mega_moe_runtime(specs, None, device_type='cpu', endpoint='tcp://127.0.0.1:29801')
        factory.assert_not_called()


@pytest.mark.parametrize(
    'spec',
    [
        MegaMoeLayerSpec(255, 256, 2, 128, 2),
        MegaMoeLayerSpec(256, 255, 2, 128, 2),
        MegaMoeLayerSpec(256, 256, 33, 128, 2),
        MegaMoeLayerSpec(256, 256, 2, 128, 5),
    ],
)
def test_direct_npu_factory_checks_device_layout_before_resources(spec):
    with (
        patch('torch.distributed.get_world_size', return_value=2),
        patch('fsdp_turbo.distributed.expert_parallel.mega_moe.dispatcher.NpuMegaMoeRuntime') as factory,
    ):
        with pytest.raises(ValueError, match='kernel contract'):
            create_mega_moe_runtime((spec,), object(), device_type='npu', endpoint='tcp://127.0.0.1:29801')
        factory.assert_not_called()


@pytest.mark.parametrize(
    "hosts,expected",
    [(["a"] * 8 + ["b"] * 8, 8), (["a"] * 16, 16), (["a", "b"] * 8, 0), (["a"] * 4 + ["b"] * 12, 0)],
)
def test_bf16_topology_uses_actual_ep_host_order(mock_npu_runtime, monkeypatch, hosts, expected):
    runtime, events = mock_npu_runtime
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: len(hosts))

    def gather(peers, value, group=None):
        peers[:] = [(value[0], host) for host in hosts]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    output, _ = runtime.forward(0, *make_inputs(torch.bfloat16))
    output.float().sum().backward()
    options = next(event[2] for event in events if isinstance(event, tuple) and event[0] == "window")
    assert options["ranks_per_node"] == expected
    runtime.close()


def _bound_experts(dispatcher="mega_moe", **plan_options):
    hidden, indices, probabilities, gate_up, down = make_inputs(torch.bfloat16)
    module = SimpleNamespace(
        gate_up_proj=gate_up,
        down_proj=down,
        num_global_experts=3,
        expert_ids_per_ep_rank=torch.arange(3),
        _mega_moe_forward=Mock(return_value=(hidden, None)),
    )
    plan = make_config(dispatcher=dispatcher, **plan_options).distributed.ep_plan
    forward = get_experts_forward_fn(None, plan, dispatcher=plan.dispatcher, module=module)
    return forward, module, hidden, indices, probabilities


@pytest.mark.parametrize("dispatcher", ["all2all", "allgather", "mc2"])
def test_shared_expert_requires_an_overlap_dispatcher(dispatcher):
    forward, module, hidden, indices, probabilities = _bound_experts(dispatcher)
    with pytest.raises(ValueError, match="Shared expert overlap"):
        forward(module, hidden, indices, probabilities, shared_expert=Mock())


def test_chunkmoe_checks_shared_callbacks_before_recompute():
    forward, module, hidden, indices, probabilities = _bound_experts("chunkmoe", chunk_moe_recompute=True)
    with pytest.raises(ValueError, match="chunk_moe_recompute=False"):
        forward(module, hidden, indices, probabilities, shared_expert=Mock())


@pytest.mark.parametrize(
    "options",
    [
        {"combine_overlap": lambda: None},
        {"seq_mask": torch.ones(1)},
        {"unknown": None},
        {"shared_expert": torch.nn.Identity(), "dispatch_overlap": torch.nn.Identity()},
        {"weights": None},
    ],
)
def test_mega_moe_forward_rejects_unsupported_options_before_execution(options):
    forward, module, hidden, indices, probabilities = _bound_experts()
    with pytest.raises(ValueError, match="MegaMoE"):
        forward(module, hidden, indices, probabilities, **options)
    module._mega_moe_forward.assert_not_called()


@pytest.mark.parametrize("callback", [None, torch.nn.Identity()])
def test_mega_moe_forward_accepts_optional_dispatch_hook_and_mask(callback):
    forward, module, hidden, indices, probabilities = _bound_experts()
    output = forward(
        module, hidden, indices, probabilities, dispatch_overlap=callback, combine_overlap=None, seq_mask=None
    )
    torch.testing.assert_close(output, hidden.float())
    assert module._mega_moe_forward.call_args.kwargs['shared_expert'] is callback


@pytest.mark.parametrize("fixed_router", [False, True])
def test_mega_moe_binding_uses_layer_routing_for_batched_inputs(fixed_router):
    forward, module, hidden, indices, probabilities = _bound_experts(fixed_router=fixed_router)
    output = forward(module, hidden.unsqueeze(0), probabilities.unsqueeze(0), indices.unsqueeze(0))
    assert output.shape == (1, 3, 4) and output.dtype == torch.float32
    states, ids, weights, *_ = module._mega_moe_forward.call_args.args
    assert states.shape == (3, 4)
    if fixed_router:
        assert ids.tolist() == [[0, 1], [1, 2], [2, 0]]
        torch.testing.assert_close(weights, torch.full_like(probabilities, 0.5))
    else:
        torch.testing.assert_close(ids, indices)
        torch.testing.assert_close(weights, probabilities)


def test_mega_moe_gathers_batched_router_weights_by_expert():
    forward, module, hidden, indices, _ = _bound_experts()
    scores = torch.arange(9, dtype=torch.float32).view(1, 3, 3)
    forward(module, hidden.unsqueeze(0), scores, indices.unsqueeze(0))
    _, ids, weights, *_ = module._mega_moe_forward.call_args.args
    torch.testing.assert_close(ids, indices)
    torch.testing.assert_close(weights, scores[0].gather(1, indices))


@pytest.mark.parametrize('filename', ['mega_moe.py', 'mega_moe_ascendc.py', 'mega_moe_eager.py'])
def test_operator_runtime_imports_do_not_depend_on_ep_module(filename):
    path = Path(__file__).resolve().parents[3] / 'fsdp_turbo' / 'ops' / 'mega_moe' / filename

    class CheckImports(ast.NodeVisitor):
        def visit_ImportFrom(self, node):
            assert not (node.module or '').startswith('fsdp_turbo.distributed'), path

        def visit_Import(self, node):
            assert all(not item.name.startswith('fsdp_turbo.distributed') for item in node.names), path

    CheckImports().visit(ast.parse(path.read_text(encoding='utf-8')))


def test_runtime_creation_is_owned_by_expert_parallel():
    import importlib

    operator_module = importlib.import_module('fsdp_turbo.ops.mega_moe')
    assert not hasattr(operator_module, 'create_mega_moe_runtime')
    assert create_mega_moe_runtime.__module__.startswith('fsdp_turbo.distributed.expert_parallel.mega_moe.')
    assert MegaMoeLayerSpec.__module__.startswith('fsdp_turbo.distributed.expert_parallel.mega_moe.')


def test_low_level_operator_computes_without_runtime():
    from fsdp_turbo.ops.mega_moe import mega_moe as compute

    values = make_inputs(torch.float64)
    expected, expected_counts = routed_experts_reference(*values, act_betas=0.7)
    actual, counts = compute(*values, act_betas=0.7)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(counts, expected_counts)
    assert actual.dtype == torch.float64
    default_situ, _ = compute(*values, activation="situglu")
    explicit_situ, _ = compute(*values, activation="situglu", act_betas=(4.0, 25.0))
    torch.testing.assert_close(default_situ, explicit_situ)
    with pytest.raises(ValueError, match="swiglu or situglu"):
        compute(*values, activation="gelu")


def test_eager_backend_rejects_native_execution_layout():
    from fsdp_turbo.ops.mega_moe import mega_moe as compute

    with pytest.raises(ValueError, match='reference EP layout'):
        compute(*make_inputs(torch.bfloat16), buffer=object())
