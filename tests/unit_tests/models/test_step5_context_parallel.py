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

"""Step5 multimodal sequence partition and Ulysses parity tests."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from fsdp_turbo.models.step.step5 import Step5Config, Step5ForConditionalGeneration, Step5VLConfig
from fsdp_turbo.models.step.step5.context_parallel import shard_step5_inputs
from fsdp_turbo.models.step.step5.indexer import _step5_gbsa_select_long_tail_regions
from fsdp_turbo.models.step.step5.layers import Step5MLP
from fsdp_turbo.models.step.step5.sparse_attention import _supports_gbsa_heads


def _build_model(sparse=False, *, enable_dsa_aux_loss=None, topk=2):
    if enable_dsa_aux_loss is None:
        enable_dsa_aux_loss = sparse
    config = Step5VLConfig(
        text_config=dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_nextn_predict_layers=0,
            num_attention_heads=8,
            num_attention_groups=4,
            head_dim=4,
            use_moe=False,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=3,
            sparse_config=dict(proxy_dim=4, sparse_indexer_num_heads=8, region_block_size=2, topk=topk)
            if sparse
            else None,
            use_dsa_all_select_fast_path=True,
            use_dsa_vectorized_aux_loss=True,
            use_dsa_hybrid_prefix_fast_path=True,
            enable_dsa_aux_loss=enable_dsa_aux_loss,
            dsa_aux_query_chunk_size=3,
        ),
        vision_config=dict(width=8, layers=1, heads=2, image_size=16, patch_size=4),
        image_token_id=31,
    )
    return Step5ForConditionalGeneration(config)


def test_step5_group_binding(monkeypatch):
    model = _build_model()
    monkeypatch.setattr(dist, "get_process_group_ranks", list)
    monkeypatch.setattr(dist, "get_world_size", len)
    bind = model.configure_context_parallel
    bind(cp_group=[0], ulysses_group=[0])
    assert model.model.cp_group is None
    with pytest.raises(ValueError, match="matching"):
        bind(cp_group=[0, 1], ulysses_group=[1, 0])
    with pytest.raises(ValueError, match="KV"):
        bind(cp_group=range(8), ulysses_group=range(8))
    bind(cp_group=[0, 1], ulysses_group=[0, 1])
    with pytest.raises(ValueError, match="already bound"):
        bind(cp_group=[0], ulysses_group=[0])


def _check_cp_parity(rank, world_size, *, sparse, use_reentrant=False, enable_dsa_aux_loss=None, topk=2):
    torch.manual_seed(42)
    model = _build_model(sparse, enable_dsa_aux_loss=enable_dsa_aux_loss, topk=topk)
    ids = torch.tensor([[1, 31, 2, 3, 4, 5, 6, 7, 8, 9, 0]])
    mask = ids.ne(0)
    batch = dict(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=torch.randn(1, 3, 16, 16),
        labels=ids.masked_fill(~mask | ids.eq(31), -100),
    )
    reference = model(**batch)
    reference.loss.backward()
    gradients = {name: param.grad for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    model.configure_context_parallel(cp_group=dist.group.WORLD, ulysses_group=dist.group.WORLD)
    assert model.model.layers[1].self_attn.num_kv_heads == 4
    if sparse:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    output = model(**batch)
    output.loss.backward()

    width = (ids.size(1) + world_size - 1) // world_size
    start = rank * width
    stop = min(start + width, mask.sum().item())
    assert output.logits.size(1) == width
    torch.testing.assert_close(output.logits[:, : stop - start], reference.logits[:, start:stop])
    torch.testing.assert_close(output.loss, reference.loss)
    if sparse and (enable_dsa_aux_loss is None or enable_dsa_aux_loss):
        assert reference.aux_loss is not None
        torch.testing.assert_close(output.aux_loss, reference.aux_loss)
    else:
        assert reference.aux_loss is None and output.aux_loss is None
    for name, param in model.named_parameters():
        expected = gradients[name]
        assert (param.grad is None) == (expected is None), name
        if expected is not None:
            # Match FSDP's gradient averaging across the CP group.
            dist.all_reduce(param.grad)
            torch.testing.assert_close(param.grad / world_size, expected, rtol=1e-4, atol=1e-6, msg=name)


def _distributed_cp_worker(rank, world_size, init_method):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_cp_parity(rank, world_size, sparse=False)
        _check_cp_parity(rank, world_size, sparse=True)
        _check_cp_parity(rank, world_size, sparse=True, use_reentrant=True)
        _check_cp_parity(rank, world_size, sparse=True, enable_dsa_aux_loss=False)
        _check_cp_parity(rank, world_size, sparse=True, enable_dsa_aux_loss=False, topk=5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
@pytest.mark.parametrize("world_size", [2, 4])
def test_step5_cp_parity(tmp_path, world_size):
    try:
        dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
    except RuntimeError as error:
        if "unsupported gloo device" not in str(error).lower():
            raise
        pytest.skip(str(error))
    mp.spawn(_distributed_cp_worker, args=(world_size, (tmp_path / "store").as_uri()), nprocs=world_size, join=True)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_step5_sparse_head_shards(groups):
    query = torch.empty(1, 8, groups * 16, 192)
    key = torch.empty(1, 8, groups, 192)
    assert _supports_gbsa_heads(query, key)
    assert _supports_gbsa_heads(query[0], key[0])
    assert not _supports_gbsa_heads(query[:, :, :-1], key)
    indices, counts = _step5_gbsa_select_long_tail_regions(
        torch.randn(8, groups * 4, 8),
        torch.randn(513, 8),
        torch.randn(8, groups, 4),
        4104,
        8,
        512,
    )
    assert indices.shape == (groups, 8, 513)
    assert counts.shape == (groups, 8)
    assert torch.all(counts[:, -1] == 513)


def test_step5_local_positions_and_full_mask(monkeypatch):
    group = object()
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group: 3)
    hidden = torch.randn(1, 11, 4)
    positions = torch.arange(11)[None]
    mask = positions < 10
    local, pos, padded, metadata = shard_step5_inputs(hidden, positions, mask, False, group, group)
    assert metadata.ulysses_group is group
    assert local.shape == (1, 3, 4)
    torch.testing.assert_close(local[:, :2], hidden[:, 9:])
    assert pos.tolist() == [[9, 10, 11]]
    assert metadata.full.valid_lengths == [10]
    assert metadata.full.attention_mask is padded and padded.shape == (1, 12)
    assert metadata.position_ids is pos and metadata.full.position_ids.shape == (1, 12)
    with pytest.raises(ValueError, match="zero-based"):
        shard_step5_inputs(hidden, positions % 5, mask, False, group, group)
    with pytest.raises(ValueError, match="right-padding"):
        shard_step5_inputs(hidden, positions, mask.flip(1), False, group, group)


def test_step5_dense_projection_backward_layout():
    mlp = Step5MLP(Step5Config(hidden_size=8), intermediate_size=16, limit=7.0)
    hidden = torch.randn(1, 1280, 8, requires_grad=True)
    inputs = (hidden, *mlp.parameters())
    expected = torch.autograd.grad(mlp(hidden).sum(), inputs)
    projections = []
    handles = [
        layer.register_forward_hook(lambda _layer, _args, output: projections.append(output))
        for layer in (mlp.gate_proj, mlp.up_proj)
    ]
    try:
        loss = mlp(hidden, contiguous_grads=True).sum()
    finally:
        for handle in handles:
            handle.remove()
    strides = []
    for output in projections:
        output.register_hook(lambda grad: strides.append(grad.stride()))
    actual = torch.autograd.grad(loss, inputs)
    assert strides == [(1280 * 16, 16, 1)] * 2
    torch.testing.assert_close(actual, expected)
