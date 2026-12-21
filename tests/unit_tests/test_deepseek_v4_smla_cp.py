"""Compare packed sparse training against independently evaluated HF documents."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4ForCausalLM
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4ForCausalLM as HFDeepseekV4ForCausalLM,
)


@pytest.fixture(autouse=True)
def single_rank_group(tmp_path):
    if not dist.is_gloo_available():
        pytest.skip("Gloo is required for native CP coverage")
    dist.init_process_group("gloo", init_method=(tmp_path / "single_rank").as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _cp_model(config):
    model = DeepseekV4ForCausalLM(config)
    model.set_context_parallel_group(dist.group.WORLD)
    return model


@pytest.fixture(name="eager_backend")
def _eager_backend_fixture():
    from fsdp_turbo.ops import registry

    previous = registry._OPS_BACKEND_CONFIG
    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    try:
        yield
    finally:
        registry.set_ops_backend_config(previous or {})


def _small_config(*, num_hash_layers=1):
    config = DeepseekV4Config(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=512,
        moe_intermediate_size=16,
        n_routed_experts=3,
        n_shared_experts=1,
        num_experts_per_tok=2,
        num_hash_layers=num_hash_layers,
        compress_ratios=[0, 4, 128],
        layer_types=['sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention'],
        sliding_window=8,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        partial_rotary_factor=0.5,
        max_position_embeddings=512,
        num_nextn_predict_layers=0,
        tie_word_embeddings=False,
        use_cache=False,
        attention_dropout=0.0,
    )
    config.use_sparse_flash_attn = True
    config._attn_implementation = 'eager'
    config._experts_implementation = 'eager'
    return config


def test_packed_smla_matches_hf_forward_and_gradients(eager_backend):
    torch.manual_seed(19)
    config = _small_config()
    reference = HFDeepseekV4ForCausalLM(config)
    candidate = _cp_model(config)
    candidate.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 32, (1, 262))
    positions = torch.cat((torch.arange(129), torch.arange(133)))[None]
    expected = torch.cat(
        [reference(input_ids=tokens[:, :129]).logits, reference(input_ids=tokens[:, 129:]).logits], dim=1
    )
    actual = candidate(input_ids=tokens, position_ids=positions).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    gradient = torch.randn_like(actual)
    (actual * gradient).sum().backward()
    (expected * gradient).sum().backward()
    expected_params = dict(reference.named_parameters())
    for name, parameter in candidate.named_parameters():
        ref = expected_params[name]
        if ref.grad is None:
            assert parameter.grad is None or not torch.count_nonzero(parameter.grad)
        else:
            torch.testing.assert_close(parameter.grad, ref.grad, atol=1e-4, rtol=1e-3, msg=name)


@pytest.mark.parametrize("coefficient,context", [(0.1, None), (0.0, {}), (0.1, {})])
def test_smla_rejects_indexer_loss_before_attention(coefficient, context):
    from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4Attention

    attention = SimpleNamespace(
        training=True,
        layer_type="compressed_sparse_attention",
        config=SimpleNamespace(indexer_loss_coeff=coefficient),
        cp_group=object(),
    )
    # No tensor or process group operations may precede this error.
    with torch.enable_grad(), pytest.raises(NotImplementedError, match="indexer KL training"):
        DeepseekV4Attention.forward(
            attention,
            None,
            {},
            None,
            attention_indexer_loss=context,
        )
    assert attention.config.indexer_loss_coeff == coefficient


@pytest.mark.parametrize(
    "training,grad_enabled,layer_type,coefficient,context",
    [
        (True, True, "compressed_sparse_attention", 0.0, None),
        (False, True, "compressed_sparse_attention", 0.1, {}),
        (True, False, "compressed_sparse_attention", 0.1, {}),
        (True, True, "sliding_attention", 0.1, {}),
        (True, True, "heavily_compressed_attention", 0.1, {}),
    ],
)
def test_smla_indexer_guard_preserves_other_paths(training, grad_enabled, layer_type, coefficient, context):
    from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4Attention

    attention = SimpleNamespace(
        training=training,
        layer_type=layer_type,
        config=SimpleNamespace(indexer_loss_coeff=coefficient),
        cp_group=object(),
    )
    # Reaching the existing cache validation proves the indexer guard was bypassed.
    cache = SimpleNamespace(get_seq_length=lambda: 1)
    with torch.set_grad_enabled(grad_enabled), pytest.raises(ValueError, match="populated cache"):
        DeepseekV4Attention.forward(
            attention,
            None,
            {},
            None,
            past_key_values=cache,
            attention_indexer_loss=context,
        )


def test_native_cp_rejects_mtp_when_enabled():
    config = _small_config()
    config.num_nextn_predict_layers = 1
    with pytest.raises(NotImplementedError, match="MTP"):
        _cp_model(config)


@pytest.mark.parametrize("explicit_shift", [False, True])
def test_packed_loss_matches_independent_documents(eager_backend, explicit_shift):
    torch.manual_seed(29)
    model = _cp_model(_small_config())
    tokens = torch.randint(0, 32, (2, 13))
    positions = torch.cat((torch.arange(5), torch.arange(8)))[None]
    labels = tokens.clone()
    labels[:, 2] = -100
    saved_labels = labels.clone()
    kwargs = {}
    if explicit_shift:
        shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
        saved_shifted = shifted.clone()
        kwargs["shift_labels"] = shifted
    actual = model(input_ids=tokens, position_ids=positions, labels=labels, **kwargs).loss
    first = model(input_ids=tokens[:, :5], labels=labels[:, :5]).loss
    second = model(input_ids=tokens[:, 5:], labels=labels[:, 5:]).loss
    expected = (first * 6 + second * 14) / 20
    torch.testing.assert_close(actual, expected)
    parameters = tuple(model.parameters())
    actual_grads = torch.autograd.grad(actual, parameters, allow_unused=True)
    expected_grads = torch.autograd.grad(expected, parameters, allow_unused=True)
    for got, ref in zip(actual_grads, expected_grads):
        if ref is None:
            assert got is None or not torch.count_nonzero(got)
        else:
            torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-3)
    torch.testing.assert_close(labels, saved_labels)
    if explicit_shift:
        torch.testing.assert_close(shifted, saved_shifted)


def test_smla_rejects_builtin_cp_loss_before_forward(monkeypatch):
    model = _cp_model(_small_config())
    model.set_context_parallel_group(object())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    with pytest.raises(NotImplementedError, match="globally aligned targets"):
        model(input_ids=torch.ones(1, 8, dtype=torch.long), labels=torch.ones(1, 8, dtype=torch.long))


def test_eager_fixture_clears_previously_resolved_backend(request):
    from fsdp_turbo.ops import registry
    from fsdp_turbo.ops.sparse_flash_mla import indexed_sparse_attention

    def stale_backend(*args, **kwargs):
        raise AssertionError("A previously resolved backend must not survive fixture setup")

    registry._CALLABLE_CACHE["sparse_flash_mla"] = {"cpu": stale_backend}
    request.getfixturevalue("eager_backend")
    output = indexed_sparse_attention(
        torch.ones(1, 1, 1, 2),
        torch.ones(1, 1, 2),
        torch.zeros(1),
        torch.zeros(1, 1, 1, dtype=torch.int32),
        1.0,
    )
    torch.testing.assert_close(output, torch.full_like(output, torch.sigmoid(torch.tensor(2.0))))


@pytest.mark.parametrize("selection", [10, torch.tensor([1, 4, 5, 8, 12])])
def test_packed_shift_labels_with_selected_logits(eager_backend, selection):
    model = _cp_model(_small_config()).eval()
    tokens = torch.randint(0, 32, (1, 13))
    positions = torch.cat((torch.arange(5), torch.arange(8)))[None]
    indices = slice(-selection, None) if isinstance(selection, int) else selection
    shifted = torch.nn.functional.pad(tokens, (0, 1), value=-100)[:, 1:]
    selected_targets = shifted[:, indices].clone()
    shifted[:, 4] = -100
    with torch.no_grad():
        output = model(
            input_ids=tokens,
            position_ids=positions,
            labels=tokens,
            shift_labels=selected_targets,
            logits_to_keep=selection,
        )
    expected = torch.nn.functional.cross_entropy(output.logits.flatten(0, 1), shifted[:, indices].flatten())
    torch.testing.assert_close(output.loss, expected)


@pytest.mark.parametrize("lengths", [(1, 2, 3), (4, 5, 7), (127, 128, 129)])
def test_packed_compression_boundaries_match_hf(eager_backend, lengths):
    torch.manual_seed(41)
    reference = HFDeepseekV4ForCausalLM(_small_config()).eval()
    candidate = _cp_model(_small_config()).eval()
    candidate.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 32, (1, sum(lengths)))
    positions = torch.cat([torch.arange(length) for length in lengths])[None]
    with torch.no_grad():
        expected = torch.cat([reference(input_ids=part).logits for part in tokens.split(lengths, dim=1)], dim=1)
        actual = candidate(input_ids=tokens, position_ids=positions).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("positions", [[1, 2, 3], [0, 1, 3], [0, 1, -1], [0, 1, 1]])
def test_smla_rejects_invalid_document_positions(eager_backend, positions):
    model = _cp_model(_small_config())
    with pytest.raises(ValueError, match="start at position zero"):
        model(input_ids=torch.ones(1, len(positions), dtype=torch.long), position_ids=torch.tensor([positions]))


@pytest.mark.parametrize("mask", [[1, 1, 1], [1, 1, 0]])
def test_smla_rejects_attention_masks(eager_backend, mask):
    model = _cp_model(_small_config())
    with pytest.raises(ValueError, match="unpadded inputs"):
        model(input_ids=torch.ones(1, len(mask), dtype=torch.long), attention_mask=torch.tensor([mask]))


def _cp_forward_and_backward_worker(rank, rendezvous, world_size=2, tnd=False):
    from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
    from fsdp_turbo.ops import registry

    torch.set_num_threads(1)
    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=90)
    )
    try:
        for packed in (False, True):
            torch.manual_seed(53)
            config = _small_config(num_hash_layers=0)
            config.compress_ratios = [0, 4, 8]
            reference = HFDeepseekV4ForCausalLM(config)
            candidate = _cp_model(config)
            candidate.load_state_dict(reference.state_dict())
            candidate.set_context_parallel_group(dist.group.WORLD)
            batch = 1 if tnd else 2
            full_hidden = torch.randn(batch, 16, config.hidden_size, requires_grad=True)
            gradient = torch.randn(batch, 16, config.vocab_size)
            lengths = ([(3, 6, 7)] if tnd else [(3, 13), (9, 7)]) if packed else [(16,)] * batch
            positions = torch.stack([torch.cat([torch.arange(length) for length in row]) for row in lengths])
            expected = torch.cat(
                [
                    torch.cat(
                        [reference(inputs_embeds=part).logits for part in full_hidden[row : row + 1].split(sizes, 1)],
                        dim=1,
                    )
                    for row, sizes in enumerate(lengths)
                ],
                dim=0,
            )
            local_length = 16 // world_size
            shard = slice(rank * local_length, (rank + 1) * local_length)
            hidden = full_hidden[:, shard].detach().clone().requires_grad_()
            extra = (
                {"cu_seqlens": torch.tensor([0] + list(torch.tensor(lengths[0]).cumsum(0)), dtype=torch.int32)}
                if tnd
                else {}
            )
            with patch.object(modeling, "indexed_sparse_attention", wraps=modeling.indexed_sparse_attention) as op:
                actual = candidate(
                    inputs_embeds=hidden, position_ids=positions[:, shard] if packed else None, **extra
                ).logits
            if tnd:
                assert op.call_count == config.num_hidden_layers
                if packed and world_size == 2:
                    q, kv, cmp = ([0, 3, 8], [0, 3, 8], [0, 0, 1]) if rank == 0 else ([0, 1, 8], [0, 6, 13], [0, 1, 2])
                    for call in op.call_args_list:
                        assert call.kwargs["layout"] == "TND"
                        assert call.kwargs["cu_seqlens"].tolist() == q
                        assert call.kwargs["cu_seqlens_ori_kv"].tolist() == kv
                    assert op.call_args_list[1].kwargs["cu_seqlens_cmp_kv"].tolist() == cmp
            torch.testing.assert_close(actual, expected[:, shard], atol=2e-5, rtol=2e-4)
            (actual * gradient[:, shard]).sum().backward()
            (expected * gradient).sum().backward()
            torch.testing.assert_close(hidden.grad, full_hidden.grad[:, shard], atol=1e-4, rtol=1e-3)
            expected_params = dict(reference.named_parameters())
            for name, parameter in candidate.named_parameters():
                combined = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
                dist.all_reduce(combined)
                target = expected_params[name].grad
                if target is None:
                    assert not torch.count_nonzero(combined), name
                else:
                    torch.testing.assert_close(combined, target, atol=1e-4, rtol=1e-3, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for CPU context-parallel coverage")
def test_two_rank_smla_matches_independent_hf_documents(tmp_path):
    mp.spawn(_cp_forward_and_backward_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


@pytest.mark.parametrize("fused_indexer", [False, True])
def test_no_cp_keeps_original_forward_and_gradients(monkeypatch, fused_indexer):
    from fsdp_turbo.models.deepseek.deepseek_v4 import modeling

    def unexpected(*args, **kwargs):
        raise AssertionError("No CP data preparation is allowed without a configured group")

    monkeypatch.setattr(modeling, "prepare_context_parallel_positions", unexpected)
    monkeypatch.setattr(modeling.ContextParallelPreprocess, "prepare", unexpected)
    torch.manual_seed(71)
    config = _small_config()
    config.ops = {"lightning_indexer_v2": "ascendc" if fused_indexer else "eager"}
    reference = HFDeepseekV4ForCausalLM(config)
    candidate = DeepseekV4ForCausalLM(config)
    candidate.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, config.vocab_size, (2, 13))
    expected = reference(input_ids=tokens, labels=tokens)
    actual = candidate(input_ids=tokens, labels=tokens)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    for name, parameter in candidate.named_parameters():
        target = dict(reference.named_parameters())[name].grad
        if target is None:
            assert parameter.grad is None or not torch.count_nonzero(parameter.grad), name
        else:
            torch.testing.assert_close(parameter.grad, target, atol=1e-5, rtol=1e-3, msg=name)


def test_clearing_cp_group_restores_ordinary_path():
    model = _cp_model(_small_config()).eval()
    model.set_context_parallel_group(None)
    assert model.model.cp_group is None
    assert all(layer.self_attn.cp_group is None for layer in model.model.layers)
    with torch.no_grad():
        model(input_ids=torch.ones(1, 8, dtype=torch.long))


def test_native_cp_checkpoint_roundtrip(tmp_path, eager_backend):
    torch.manual_seed(79)
    config = _small_config()
    model = _cp_model(config).eval()
    model.save_pretrained(tmp_path)
    reloaded = DeepseekV4ForCausalLM.from_pretrained(tmp_path).eval()
    reloaded.set_context_parallel_group(dist.group.WORLD)
    tokens = torch.randint(0, config.vocab_size, (1, 13))
    positions = torch.cat((torch.arange(5), torch.arange(8)))[None]
    with torch.no_grad():
        expected = model(input_ids=tokens, position_ids=positions).logits
        actual = reloaded(input_ids=tokens, position_ids=positions).logits
    torch.testing.assert_close(actual, expected)


def test_builtin_model_lookup_without_external_library():
    from fsdp_turbo.models import DeepseekV4ForCausalLM as exported
    from fsdp_turbo.models.utils import get_model_by_name

    assert get_model_by_name("deepseek_v4") is DeepseekV4ForCausalLM
    assert exported is DeepseekV4ForCausalLM


def test_native_cp_requires_sparse_attention_switch():
    config = _small_config()
    config.use_sparse_flash_attn = False
    model = DeepseekV4ForCausalLM(config)
    with pytest.raises(ValueError, match="use_sparse_flash_attn=True"):
        model.set_context_parallel_group(dist.group.WORLD)
    assert model.model.cp_group is None
    model.set_context_parallel_group(None)


def test_hf_checkpoint_loads_without_external_library(tmp_path):
    torch.manual_seed(83)
    config = _small_config()
    reference = HFDeepseekV4ForCausalLM(config).eval()
    reference.save_pretrained(tmp_path, save_original_format=False)
    loaded, info = DeepseekV4ForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)


def test_checkpoint_rejects_missing_weights(tmp_path):
    from safetensors.torch import load_file, save_file

    reference = HFDeepseekV4ForCausalLM(_small_config())
    reference.save_pretrained(tmp_path, save_original_format=False)
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    weights.pop(next(key for key in weights if key.endswith("embed_tokens.weight")))
    save_file(weights, path, metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="missing_keys"):
        DeepseekV4ForCausalLM.from_pretrained(tmp_path)


def test_checkpoint_allows_reduced_depth(tmp_path):
    config = _small_config()
    HFDeepseekV4ForCausalLM(config).save_pretrained(tmp_path, save_original_format=False)
    config.num_hidden_layers = 1
    loaded = DeepseekV4ForCausalLM.from_pretrained(tmp_path, config=config)
    assert len(loaded.model.layers) == 1


def test_native_checkpoint_converts_experts_without_external_library(tmp_path):
    from safetensors.torch import load_file, save_file

    reference = HFDeepseekV4ForCausalLM(_small_config())
    reference.save_pretrained(tmp_path, save_original_format=True)
    path = tmp_path / "model.safetensors"
    # Published native checkpoints use unprefixed layers and per-expert weights.
    weights = {key.removeprefix("model."): value for key, value in load_file(path).items()}
    assert "layers.0.attn.wq_a.weight" in weights
    assert "layers.0.ffn.experts.0.w1.weight" in weights
    save_file(weights, path, metadata={"format": "pt"})
    loaded = DeepseekV4ForCausalLM.from_pretrained(tmp_path)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)


def test_native_cp_rejects_incomplete_global_tnd_bounds():
    model = _cp_model(_small_config())
    with pytest.raises(ValueError, match="global packed input"):
        model(input_ids=torch.ones(1, 8, dtype=torch.long), cu_seqlens=torch.tensor([0, 3, 7]))


@pytest.mark.parametrize("world_size", [2, 4])
def test_tnd_cp_matches_independent_hf_documents(tmp_path, world_size):
    mp.spawn(
        _cp_forward_and_backward_worker,
        args=((tmp_path / "tnd_rendezvous").as_uri(), world_size, True),
        nprocs=world_size,
        join=True,
    )


def test_legacy_tnd_accepts_native_cp(eager_backend):
    torch.manual_seed(67)
    cfg = _small_config()
    reference = HFDeepseekV4ForCausalLM(cfg)
    candidate = _cp_model(cfg)
    candidate.load_state_dict(reference.state_dict())
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    actual = candidate(ids, sfa_layout="TND", actual_seq_len=torch.tensor([3, 16])).logits
    expected = torch.cat([reference(part).logits for part in ids.split([3, 13], dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("lengths", [(3, 9, 17, 6), (1, 2, 3)])
@pytest.mark.parametrize("use_cp,topk", [(True, 512), (False, 512), (False, 2)])
def test_tnd_shares_metadata_and_batches_projection(lengths, topk, use_cp, eager_backend):
    from itertools import accumulate

    from fsdp_turbo.models.deepseek.deepseek_v4 import modeling

    torch.manual_seed(325)
    config = _small_config(num_hash_layers=0)
    config.index_topk = topk
    config.compress_rates["heavily_compressed_attention"] = 8
    candidate = _cp_model(config) if use_cp else DeepseekV4ForCausalLM(config)
    reference = HFDeepseekV4ForCausalLM(config)
    reference.load_state_dict(candidate.state_dict())
    hidden = torch.randn(1, sum(lengths), config.hidden_size, requires_grad=True)
    source = hidden.detach().clone().requires_grad_()
    expected = torch.cat([reference(inputs_embeds=x).logits for x in source.split(lengths, dim=1)], dim=1)
    bounds = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    csa = candidate.model.layers[1].self_attn.compressor
    with (
        patch.object(modeling, "indexed_sparse_attention", wraps=modeling.indexed_sparse_attention) as attention,
        patch.object(modeling, "lightning_indexer_v2", wraps=modeling.lightning_indexer_v2) as indexer,
        patch.object(csa.kv_proj, "forward", wraps=csa.kv_proj.forward) as project,
        patch.object(csa.indexer.kv_proj, "forward", wraps=csa.indexer.kv_proj.forward) as index_project,
    ):
        actual = candidate(inputs_embeds=hidden, cu_seqlens=bounds).logits
    assert project.call_count == index_project.call_count == indexer.call_count == 1
    metadata = indexer.call_args.kwargs["tnd"]
    assert indexer.call_args.kwargs["layout"] == "TND"
    assert all(call.kwargs["tnd"] is metadata for call in attention.call_args_list)
    indices = attention.call_args_list[1].kwargs["compressed_topk_indices"]
    if max(lengths) < 4:
        assert indices is None
    else:
        assert indices.dtype == torch.int32
        assert indices.shape == (sum(lengths), min(topk, max(lengths) // 4))
        assert (indices[: lengths[0]] == -1).all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    grad = torch.randn_like(expected)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(hidden.grad, source.grad, atol=1e-4, rtol=1e-3)
