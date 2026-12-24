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

"""Redispatch row layout, collective boundaries and upstream autograd wiring."""

import sys
from contextlib import nullcontext
from datetime import timedelta
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from test_mega_moe import make_config, make_inputs

from fsdp_turbo.distributed.expert_parallel.mega_moe import MegaMoeLayerSpec
from fsdp_turbo.distributed.expert_parallel.mega_moe.redispatch import (
    finish_bf16_redispatch,
    prepare_bf16_redispatch,
    rebuild_bf16_dispatch,
    start_bf16_redispatch,
)
from fsdp_turbo.distributed.expert_parallel.mega_moe.runtime import NpuMegaMoeRuntime, _SharedBackwardOrder


def _source(rank, dtype, concentrated):
    hidden = (torch.arange(12).view(3, 4) + rank * 100).bfloat16()
    indices = torch.tensor([[3, 0], [2, 3], [3, 1]] if rank == 0 else [[1, 3], [3, 0], [3, 2]])
    if concentrated:
        indices = torch.tensor([[0, 1]] * 3)
    probabilities = (torch.arange(6).view(3, 2).float() * 0.0031 + rank + 1.0007).to(dtype)
    return hidden, indices, probabilities


def _redispatch_worker(rank, rendezvous):
    dist.init_process_group(
        'gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for dtype in [torch.bfloat16, torch.float32]:
            for concentrated in [False, True]:
                hidden, indices, probabilities = _source(rank, dtype, concentrated)
                capacity = 16
                host_reads = []
                original_tolist = torch.Tensor.tolist

                def read_control(value, host_reads=host_reads, original_tolist=original_tolist):  # pylint: disable=dangerous-default-value
                    host_reads.append(value.numel())
                    return original_tolist(value)

                with (
                    patch.object(torch.Tensor, 'tolist', read_control),
                    patch.object(torch.Tensor, 'item', side_effect=AssertionError('extra host scalar read')),
                ):
                    metadata = prepare_bf16_redispatch(indices, dist.group.WORLD, 2, capacity)
                assert host_reads == [5]
                indices.zero_()
                with (
                    patch.object(torch.Tensor, 'tolist', side_effect=AssertionError('backward host metadata read')),
                    patch.object(torch.Tensor, 'item', side_effect=AssertionError('backward host scalar read')),
                    patch.object(torch, 'argsort', side_effect=AssertionError('backward metadata sorting')),
                    patch.object(dist, 'all_reduce', side_effect=AssertionError('backward metadata collective')),
                ):
                    packed = rebuild_bf16_dispatch(hidden, probabilities, metadata)
                    refreshed = rebuild_bf16_dispatch(hidden + 2, probabilities * 2, metadata)
                    pending = start_bf16_redispatch(hidden + 2, probabilities * 2, metadata)
                    asynchronous = finish_bf16_redispatch(pending)
                expected_x, expected_p = [], []
                for expert in range(rank * 2, rank * 2 + 2):
                    for source in range(2):
                        states, ids, weights = _source(source, dtype, concentrated)
                        for token in range(3):
                            for slot in range(2):
                                if ids[token, slot] == expert:
                                    expected_x.append(states[token])
                                    expected_p.append(weights[token, slot])
                rows = len(expected_x)
                token_bytes = capacity * 4 * 2
                offset = (token_bytes + 511) // 512 * 512
                actual_x = packed[:token_bytes].view(torch.bfloat16).view(capacity, 4)
                actual_p = packed[offset : offset + capacity * probabilities.element_size()].view(dtype)
                assert packed.dtype == torch.uint8 and packed.is_contiguous()
                assert packed.numel() == offset + ((capacity * probabilities.element_size() + 511) // 512 * 512)
                if rows:
                    torch.testing.assert_close(actual_x[:rows], torch.stack(expected_x), rtol=0, atol=0)
                    torch.testing.assert_close(actual_p[:rows], torch.stack(expected_p), rtol=0, atol=0)
                    refreshed_x = refreshed[:token_bytes].view(torch.bfloat16).view(capacity, 4)
                    refreshed_p = refreshed[offset : offset + capacity * probabilities.element_size()].view(dtype)
                    torch.testing.assert_close(refreshed_x[:rows], torch.stack(expected_x) + 2, rtol=0, atol=0)
                    torch.testing.assert_close(refreshed_p[:rows], torch.stack(expected_p) * 2, rtol=0, atol=0)
                    torch.testing.assert_close(asynchronous[: rows * 4 * 2], refreshed[: rows * 4 * 2], rtol=0, atol=0)
                    torch.testing.assert_close(
                        asynchronous[offset : offset + rows * probabilities.element_size()],
                        refreshed[offset : offset + rows * probabilities.element_size()],
                        rtol=0,
                        atol=0,
                    )
                    assert refreshed.data_ptr() != packed.data_ptr()
                else:
                    assert rank == 1 and concentrated
        hidden, indices, probabilities = _source(rank, torch.float32, True)
        with pytest.raises(ValueError, match='max_recv_tokens'):
            prepare_bf16_redispatch(indices, dist.group.WORLD, 2, 4)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_redispatch_preserves_canonical_rows_and_reports_capacity_collectively(tmp_path):
    torch.multiprocessing.spawn(_redispatch_worker, args=(str(tmp_path / 'redispatch_init'),), nprocs=2)


def test_redispatch_configuration_is_explicit():
    assert make_config().distributed.ep_plan.mega_moe_redispatch is False
    assert make_config(mega_moe_redispatch=True).distributed.ep_plan.mega_moe_redispatch is True
    for options in [
        {'mega_moe_redispatch': 1},
        {'mega_moe_redispatch': True, 'dispatcher': 'all2all'},
    ]:
        with pytest.raises(ValueError, match='redispatch'):
            make_config(**options)


@pytest.mark.parametrize('fixed_router', [False, True])
@pytest.mark.parametrize('overlap', [False, True])
def test_actual_deepep_autograd_rebuilds_only_at_backward_and_keeps_graphs_independent(
    monkeypatch, fixed_router, overlap
):
    import importlib

    from fsdp_turbo.ops.mega_moe.mega_moe_ascendc import mega_moe_ascendc

    operator = importlib.import_module('fsdp_turbo.ops.mega_moe.mega_moe')
    monkeypatch.setattr(operator, 'dispatch_op', lambda name, *args, **kwargs: mega_moe_ascendc(*args, **kwargs))
    upstream = pytest.importorskip('deep_ep_experimental.megamoe._autograd')
    events, rebuilt, buffers = [], [], []

    class Plan:
        def forward(self, out, hidden, ids, probabilities, gate_up, down, max_recv, limit, mode, timer, save_x):
            assert mode == 'none' and save_x is False
            events.append('forward')
            out.copy_(hidden * 2)
            return SimpleNamespace(
                y=out,
                counts=torch.zeros(3, dtype=torch.int32),
                saved_state=torch.ones(8, dtype=torch.uint8),
                dispatch_output=None,
            )

        def backward(self, gradient, probabilities, gate_up, down, counts, saved, dispatched, *options):
            events.append('backward')
            assert dispatched.dtype == torch.uint8 and dispatched.numel() == 24
            return SimpleNamespace(
                dx=gradient * 2,
                dtopk_weights=torch.zeros_like(probabilities),
                dw1=torch.zeros_like(gate_up),
                dw2=torch.zeros_like(down),
            )

    class Buffer:
        def __init__(self, group, **options):
            self.__dict__.update(options)
            self._runtime = SimpleNamespace(
                ensure_alive=lambda: None, use_bf16_caller_stream=lambda: None, use_caller_stream=lambda: None
            )
            self._lock = RLock()
            self.dispatch_rebuilder = None
            self.destroy = Mock()
            buffers.append(self)

    plan = Plan()

    def compute(output, gate_up, down, buffer, **options):
        config = SimpleNamespace(save_type=buffer.gmm1_save_type, max_recv=buffer.max_recv_tokens, limit=10.0)
        upstream.BF16Function.apply(
            buffer, plan, config, buffer.x, buffer.topk_idx, buffer.topk_weights, gate_up, down, output
        )

    def prepare(ids, *options):
        events.append('prepare')
        return SimpleNamespace(ids=ids.clone(), source_rows=ids, send_order=ids, recv_order=ids, max_recv_tokens=128)

    def rebuild(hidden, probabilities, metadata):
        events.append('redispatch')
        rebuilt.append((hidden.clone(), metadata.ids.clone(), probabilities.clone()))
        return hidden.view(torch.uint8).reshape(-1)

    def start(hidden, probabilities, metadata):
        events.append('redispatch')
        return hidden, probabilities, metadata

    def finish(pending, packed=None):
        hidden, probabilities, metadata = pending
        rebuilt.append((hidden.clone(), metadata.ids.clone(), probabilities.clone()))
        return hidden.view(torch.uint8).reshape(-1)

    class Stream:
        def wait_stream(self, other):
            pass

        def synchronize(self):
            pass

    monkeypatch.setitem(
        sys.modules, 'deep_ep_experimental.megamoe', SimpleNamespace(SymmBuffer=Buffer, bf16_mega_moe=compute)
    )
    monkeypatch.setattr('fsdp_turbo.distributed.expert_parallel.mega_moe.redispatch.rebuild_bf16_dispatch', rebuild)
    monkeypatch.setattr('fsdp_turbo.distributed.expert_parallel.mega_moe.runtime.prepare_bf16_redispatch', prepare)
    monkeypatch.setattr('fsdp_turbo.distributed.expert_parallel.mega_moe.redispatch.start_bf16_redispatch', start)
    monkeypatch.setattr('fsdp_turbo.distributed.expert_parallel.mega_moe.redispatch.finish_bf16_redispatch', finish)
    monkeypatch.setattr(torch.accelerator, 'Stream', Stream, raising=False)
    monkeypatch.setattr(torch.accelerator, 'current_stream', Stream)
    monkeypatch.setattr(torch.accelerator, 'stream', lambda stream: nullcontext(), raising=False)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda tensor, stream: None)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda group: [0, 1])
    monkeypatch.setattr(dist, 'get_backend', lambda group: 'hccl')
    monkeypatch.setattr(dist, 'new_group', lambda **options: 'control')
    monkeypatch.setattr(dist, 'destroy_process_group', lambda group: None)
    monkeypatch.setattr(
        dist, 'all_gather_object', lambda peers, value, group=None: peers.__setitem__(slice(None), [value] * 2)
    )
    runtime = NpuMegaMoeRuntime(
        (MegaMoeLayerSpec(4, 3, 3, 8, 2, act_betas=10.0, fixed_router=fixed_router),) * 2,
        object(),
        'tcp://127.0.0.1:28997',
        redispatch=True,
    )
    inputs = [make_inputs(torch.bfloat16) for _ in range(2)]
    with torch.no_grad():
        inputs[1][0].add_(3)
        if not fixed_router:
            inputs[1][1].copy_((inputs[1][1] + 1) % 6)
    snapshots = [(values[0].clone(), values[1].clone()) for values in inputs]
    outputs = []
    for layer, values in enumerate(inputs):
        shared = []

        def shared_expert(transform=None, values=values, shared=shared):  # pylint: disable=dangerous-default-value
            assert buffers[0].dispatch_rebuilder is None
            shared.append((values[0] if transform is None else transform(values[0])) * 3)
            return shared[-1]

        routed = runtime.forward(
            layer,
            values[0],
            values[1].int(),
            values[2],
            values[3].clone(),
            values[4].clone(),
            **({'shared_expert': shared_expert} if overlap else {}),
        )[0]
        outputs.append(routed + shared[-1] if overlap else routed)
    forward_events = ['prepare', 'forward', 'forward'] if fixed_router else ['prepare', 'forward'] * 2
    assert events == forward_events and len(buffers) == 1
    assert buffers[0].dispatch_rebuilder is None and buffers[0].x is None
    with torch.no_grad():
        for values in inputs:
            if not overlap:
                values[0].zero_()
            values[1].zero_()
    for output in reversed(outputs):
        output.backward(torch.ones_like(output))
    assert events == forward_events + ['redispatch', 'backward'] * 2
    for restored, expected in zip(rebuilt, reversed(snapshots)):
        torch.testing.assert_close(restored[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(restored[1], expected[1].int(), rtol=0, atol=0)
    for values in inputs:
        torch.testing.assert_close(values[0].grad, torch.full_like(values[0], 5 if overlap else 2), rtol=0, atol=0)
    runtime.close()
    buffers[0].destroy.assert_called_once()
    assert not runtime._redispatch_metadata


def test_shared_dependency_starts_communication_before_shared_and_routed_backward():
    events = []

    class Routed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden):
            return hidden * 2

        @staticmethod
        def backward(ctx, gradient):
            events.append('routed')
            return gradient * 2

    class Shared(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden):
            return hidden * 3

        @staticmethod
        def backward(ctx, gradient):
            events.append('shared')
            return gradient * 3

    hidden = torch.randn(3, 4, requires_grad=True)
    routed = Routed.apply(hidden)
    shared = Shared.apply(_SharedBackwardOrder.apply(hidden, routed, lambda: events.append('shared_ready')))
    shared.register_hook(lambda gradient: events.append('prefetch'))
    (routed + shared).sum().backward()
    assert events == ['prefetch', 'shared', 'shared_ready', 'routed']
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 5))
