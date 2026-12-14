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

"""CPU regressions for shared DeepSeek-V4 sparse-attention metadata."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.ops import registry


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("sequence_length,window_size", [(1, 1), (1, 4), (5, 1), (5, 3), (3, 8)])
def test_sliding_indices_match_causal_visibility(batch_size, sequence_length, window_size):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Preserve causal visibility and left padding at short-sequence boundaries.
    Remarks: Compare with independently enumerated visible token sets on CPU.
    """
    indices = modeling._sliding_window_indices(batch_size, sequence_length, window_size, torch.device("cpu"))
    rows = []
    for position in range(sequence_length):
        visible = list(range(max(0, position - window_size + 1), position + 1))
        rows.append([-1] * (window_size - len(visible)) + visible)
    expected = torch.tensor([rows] * batch_size, dtype=torch.int32)
    assert indices.shape == (batch_size, sequence_length, window_size)
    assert indices.dtype == torch.int32
    torch.testing.assert_close(indices, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_sparse_positions_accept_default_broadcast_and_per_batch_rows(batch_size):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Validate positions once while preserving legal caller-owned tensors.
    Remarks: Default, broadcast and expanded batch layouts share contiguous positions.
    """
    expected = torch.arange(5).unsqueeze(0)
    default = modeling._validated_sparse_position_ids(None, batch_size, 5, torch.device("cpu"))
    assert torch.equal(default, expected)
    for positions in (expected, expected.expand(batch_size, -1)):
        actual = modeling._validated_sparse_position_ids(positions, batch_size, 5, torch.device("cpu"))
        assert actual is positions


@pytest.mark.parametrize("positions", [[[1, 2, 3, 4]], [[0, 1, 1, 3]], [[0, 1, 3, 4]], [[0, 1, 2]], [0, 1, 2, 3]])
def test_sparse_positions_reject_offset_gap_and_invalid_shape(positions):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Reject metadata that would change sparse-window positional semantics.
    Remarks: Unsupported positions must fail before attention dispatch.
    """
    with pytest.raises(NotImplementedError, match="contiguous positions"):
        modeling._validated_sparse_position_ids(torch.tensor(positions), 2, 4, torch.device("cpu"))


def test_shared_windows_preserve_attention_outputs_gradients_and_metadata(monkeypatch):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Reuse one window tensor across calls without rebuilding or mutating it.
    Remarks: Execute real CPU eager sparse attention and compare uncached Q/KV/sink gradients.
    """
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    torch.manual_seed(96)
    query_source = torch.randn(2, 2, 5, 8)
    key_value_source = torch.randn(2, 1, 5, 8)
    sink_source = torch.randn(2)
    upstream = torch.randn(2, 5, 2, 8)
    positions = torch.arange(5)
    visible = (positions[None, :] <= positions[:, None]) & (positions[None, :] > positions[:, None] - 3)
    mask = torch.zeros(1, 1, 5, 5).masked_fill(~visible, -torch.inf)
    shared = modeling._sliding_window_indices(2, 5, 3, torch.device("cpu"))
    original_indices = shared.clone()
    results = []
    for use_shared in (False, True):
        query = query_source.clone().requires_grad_()
        key_value = key_value_source.clone().requires_grad_()
        sinks = sink_source.clone().requires_grad_()
        module = SimpleNamespace(compressor=None, layer_type="sliding_attention", sliding_window=3, sinks=sinks)
        with mock.patch.object(modeling, "_sliding_window_indices", wraps=modeling._sliding_window_indices) as builder:
            outputs = [
                modeling._deepseek_v4_sparse_attention(
                    module,
                    query,
                    key_value,
                    mask,
                    8**-0.5,
                    sliding_window_indices=shared if use_shared else None,
                )[0]
                for _ in range(2)
            ]
        assert builder.call_count == (0 if use_shared else 2)
        (outputs[0] + outputs[1]).backward(upstream)
        results.append((outputs[0].detach(), query.grad, key_value.grad, sinks.grad))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(shared, original_indices)
