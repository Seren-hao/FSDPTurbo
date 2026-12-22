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

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("length", [7, 11, 12, 19])
def test_qwen4_block_mask_matches_independent_reference(length, monkeypatch):
    """Check token-index invariants and build the block-mask oracle independently."""
    pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    modeling = import_module("fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe")
    indexer = modeling.Qwen4MoeTextQSAIndexer(
        SimpleNamespace(
            hidden_size=32,
            indexer_n_heads=8,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=4,
            rms_norm_eps=1e-6,
        ),
        layer_idx=0,
    )
    batch_size, group_size, budget = 2, 4, 8
    torch.manual_seed(42)
    states = torch.randn(batch_size, length, 32)
    angles = torch.arange(length).view(1, length, 1).expand(batch_size, -1, 16).float()
    positions = (angles.cos(), angles.sin())

    # Exercise distinct valid-token layouts and check the token path's own
    # causal, padding, and uniqueness invariants instead of using it as an oracle.
    counts = torch.arange(length + 1).repeat(batch_size, 1)
    counts[1] = (counts[1] - 2).clamp_min(0)
    token_indices = indexer(states, positions, counts)
    for batch_index in range(batch_size):
        first_valid = 0 if batch_index == 0 else 2
        for query_index in range(length):
            selected = token_indices[batch_index, query_index]
            selected = selected[selected >= 0]
            assert torch.all(selected >= first_valid)
            assert torch.all(selected <= query_index)
            assert selected.unique().numel() == selected.numel()
            assert selected.numel() <= budget + group_size - 1

    # Force known block IDs, then compare qsa_id2mask against a small, direct
    # implementation of its documented dense-prefix + selected-block + tail rule.
    prefix = min(length, budget + group_size - 1)
    sparse_rows = length - prefix
    num_blocks = (length + group_size - 1) // group_size
    block_ids = torch.empty((batch_size, sparse_rows, budget // group_size), dtype=torch.int32)
    for batch_index in range(batch_size):
        for sparse_index in range(sparse_rows):
            start = (batch_index + sparse_index) % num_blocks
            block_ids[batch_index, sparse_index] = torch.tensor([start, (start + 1) % num_blocks], dtype=torch.int32)

    def fake_lightning_indexer_v2(query, key, weights, *, topk, compress_ratio, kv_sequence_length, score_dtype):
        assert topk == budget // group_size
        assert compress_ratio == group_size
        assert kv_sequence_length == length
        assert query.shape[1] == sparse_rows
        return block_ids.to(query.device)

    monkeypatch.setattr(modeling, "lightning_indexer_v2", fake_lightning_indexer_v2)
    mask = indexer(states, positions, torch.arange(length + 1).repeat(batch_size, 1), qsa_block_mask=True)

    expected = torch.zeros((batch_size, 1, length, length), dtype=torch.bool)
    keys = torch.arange(length)
    for batch_index in range(batch_size):
        for query_index in range(length):
            causal = keys <= query_index
            if query_index < prefix:
                allowed = causal
            else:
                selected_blocks = block_ids[batch_index, query_index - prefix]
                selected = torch.isin(keys // group_size, selected_blocks.long())
                tail = ((query_index + 1) % group_size != 0) & (keys // group_size == (query_index + 1) // group_size)
                allowed = causal & (selected | tail)
            expected[batch_index, 0, query_index] = allowed
    torch.testing.assert_close(mask.eq(0), expected)
