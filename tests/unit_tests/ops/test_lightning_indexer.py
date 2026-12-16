import pytest
import torch
import torch.nn.functional as F
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.lightning_indexer import lightning_indexer_score
from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2
from fsdp_turbo.ops.registry import get_op


def _reference_indexer_scores(query, pool_keys, weights, scale):
    scores = torch.einsum('bshd,bpd->bshp', query.float(), pool_keys.float())
    return torch.einsum('bsh,bshp->bsp', weights.float(), F.relu(scores * scale))


def test_lightning_indexer_score_dispatches_positionally(monkeypatch):
    calls = []

    def fake_lightning_indexer_score(*args, **kwargs):
        calls.append((args, kwargs))
        return 'scores'

    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda: torch.device('cpu'))
    monkeypatch.setitem(registry._OPERATOR_REGISTRY['lightning_indexer_score'], 'cpu', fake_lightning_indexer_score)

    result = lightning_indexer_score('q', 'pool_keys', 'weights')

    assert result == 'scores'
    assert calls == [(('q', 'pool_keys', 'weights', None, None), {})]


def test_lightning_indexer_score_has_cpu_fallback():
    assert get_op('lightning_indexer_score', 'cpu').__name__ == 'lightning_indexer_score_torch'


def test_lightning_indexer_score_cpu_matches_formula():
    torch.manual_seed(3)
    query = torch.randn(2, 3, 4, 6)
    pool_keys = torch.randn(2, 5, 6)
    weights = torch.randn(2, 3, 4)

    output = get_op('lightning_indexer_score', 'cpu')(query, pool_keys, weights, None, 0.3)

    expected = _reference_indexer_scores(query, pool_keys, weights, 0.3)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    assert output.dtype == torch.float32


def test_lightning_indexer_score_cpu_default_scale():
    torch.manual_seed(5)
    query = torch.randn(1, 2, 3, 8)
    pool_keys = torch.randn(1, 4, 8)
    weights = torch.randn(1, 2, 3)

    output = get_op('lightning_indexer_score', 'cpu')(query, pool_keys, weights)
    expected = _reference_indexer_scores(query, pool_keys, weights, query.shape[-1] ** -0.5)

    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_lightning_indexer_score_cpu_masks_invalid_candidates():
    torch.manual_seed(13)
    query = torch.randn(1, 2, 2, 4)
    pool_keys = torch.randn(1, 5, 4)
    weights = torch.randn(1, 2, 2)
    valid_candidates = torch.tensor([[[True, True, False, True, False], [False, True, True, True, True]]])

    output = get_op('lightning_indexer_score', 'cpu')(query, pool_keys, weights, valid_candidates, 0.25)

    unmasked = _reference_indexer_scores(query, pool_keys, weights, 0.25)
    float32_min = torch.finfo(torch.float32).min
    torch.testing.assert_close(output[valid_candidates], unmasked[valid_candidates], rtol=0, atol=0)
    assert torch.equal(output[~valid_candidates], torch.full(output[~valid_candidates].shape, float32_min))


@pytest.fixture(name="indexer_v2_eager")
def _indexer_v2_eager_fixture():
    previous = registry._OPS_BACKEND_CONFIG
    registry.set_ops_backend_config({"lightning_indexer_v2": "eager"})
    try:
        yield
    finally:
        registry.set_ops_backend_config(previous or {})


def test_indexer_v2_full_sequence_and_suffix_visibility(indexer_v2_eager):
    query = torch.ones(1, 10, 1, 1)
    keys = torch.tensor([[[1.0], [2.0]]])
    weights = torch.ones(1, 10, 1)
    full = lightning_indexer_v2(query, keys, weights, topk=3, compress_ratio=4)
    expected = torch.tensor([[[-1, -1, -1]] * 3 + [[0, -1, -1]] * 4 + [[1, 0, -1]] * 3], dtype=torch.int32)
    torch.testing.assert_close(full, expected, rtol=0, atol=0)
    suffix = lightning_indexer_v2(query[:, 5:], keys, weights[:, 5:], topk=3, compress_ratio=4, kv_sequence_length=10)
    torch.testing.assert_close(suffix, expected[:, 5:], rtol=0, atol=0)


@pytest.mark.parametrize(
    "prefix_length,query_length,topk", [(13, 6, 2), (257, 129, 5), (3, 1, 4), (8, 0, 3), (9, 5, 0)]
)
def test_indexer_v2_suffix_matches_full_sequence(indexer_v2_eager, prefix_length, query_length, topk):
    torch.manual_seed(83)
    query = torch.randn(2, prefix_length, 2, 8)
    keys = torch.randn(2, prefix_length // 4, 8)
    weights = torch.rand(2, prefix_length, 2)
    start = prefix_length - query_length
    expected = lightning_indexer_v2(query, keys, weights, topk=topk, compress_ratio=4)[:, start:]
    actual = lightning_indexer_v2(
        query[:, start:], keys, weights[:, start:], topk=topk, compress_ratio=4, kv_sequence_length=prefix_length
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.int32


@pytest.mark.parametrize("prefix_length,key_length", [(4, 1), (10, 3)])
def test_indexer_v2_rejects_inconsistent_prefix(indexer_v2_eager, prefix_length, key_length):
    with pytest.raises(ValueError, match="KV prefix"):
        lightning_indexer_v2(
            torch.ones(1, 5, 1, 4),
            torch.ones(1, key_length, 4),
            torch.ones(1, 5, 1),
            topk=2,
            compress_ratio=4,
            kv_sequence_length=prefix_length,
        )


@pytest.mark.parametrize("prefix_length,query_length,tail", [(10, 10, 2), (10, 5, 2), (13, 6, 1), (12, 5, 0)])
def test_indexer_v2_cann_receives_prefix_metadata(monkeypatch, prefix_length, query_length, tail):
    from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2_ascendc as backend

    calls = {}

    def metadata(*args, **kwargs):
        calls["metadata"] = kwargs
        return "metadata"

    def indexer(query, keys, weights, topk, **kwargs):
        calls["indexer"] = kwargs
        assert query.shape == (1, query_length, 2, 4)
        assert keys.shape == (1, prefix_length // 4, 1, 4)
        assert query.dtype == keys.dtype == torch.bfloat16
        return torch.zeros(1, query_length, topk, dtype=torch.int32), None

    monkeypatch.setattr(backend, "lightning_indexer_metadata", metadata)
    monkeypatch.setattr(backend, "lightning_indexer", indexer)
    backend._metadata.cache_clear()
    try:
        output = backend.lightning_indexer_v2_ascendc(
            torch.ones(1, query_length, 2, 4),
            torch.ones(1, prefix_length // 4, 4),
            torch.ones(1, query_length, 2),
            4,
            compress_ratio=4,
            layout="BSND",
            kv_sequence_length=prefix_length if query_length != prefix_length else None,
        )
        assert calls["metadata"]["max_seqlen_q"] == query_length
        assert calls["metadata"]["max_seqlen_k"] == prefix_length // 4
        for call in calls.values():
            assert call["cmp_residual_k"].tolist() == [tail]
            assert call["mask_mode"] == 3
            assert call["cmp_ratio"] == 4
        assert output.shape == (1, query_length, 4)
        assert output.dtype == torch.int32
        assert (output[..., prefix_length // 4 :] == -1).all()
    finally:
        backend._metadata.cache_clear()


@pytest.mark.parametrize("candidates", [False, True])
def test_indexer_v2_prefix_preserves_offset_mask_and_candidates(indexer_v2_eager, candidates):
    torch.manual_seed(107)
    query = torch.randn(2, 13, 2, 8)
    keys = torch.randn(2, 3, 8)
    weights = torch.rand(2, 13, 2)
    mask = torch.ones(2, 13, dtype=torch.bool)
    mask[1, -2:] = False
    options = {"topk": 4, "compress_ratio": 4, "index_offset": 17}
    if candidates:
        options.update(candidate_topk_blocks=1, candidate_block_size=2)
    full = lightning_indexer_v2(query, keys, weights, attention_mask=mask, **options)
    suffix = lightning_indexer_v2(
        query[:, 7:], keys, weights[:, 7:], attention_mask=mask[:, 7:], kv_sequence_length=13, **options
    )
    if candidates:
        full_indices, full_candidates, full_lengths = full
        indices, selected_candidates, lengths = suffix
        torch.testing.assert_close(selected_candidates.reshape(2, 6, -1), full_candidates.reshape(2, 13, -1)[:, 7:])
        torch.testing.assert_close(lengths.reshape(2, 6), full_lengths.reshape(2, 13)[:, 7:])
    else:
        full_indices, indices = full, suffix
    torch.testing.assert_close(indices, full_indices[:, 7:])
    assert (indices[1, -2:] == -1).all()


def test_indexer_v2_rejects_conflicting_prefix_and_query_start(indexer_v2_eager):
    with pytest.raises(ValueError, match="query_start must agree"):
        lightning_indexer_v2(
            torch.ones(1, 5, 1, 4),
            torch.ones(1, 2, 4),
            torch.ones(1, 5, 1),
            topk=2,
            compress_ratio=4,
            kv_sequence_length=10,
            query_start=4,
        )
