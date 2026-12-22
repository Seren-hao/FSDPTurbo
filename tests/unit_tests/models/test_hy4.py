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

"""Check Hy4 model paths against native multimodal training."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("transformers.models.hy_v4_vl")

from transformers.models.hy_v4_vl.modeling_hy_v4_vl import (
    HYV4VLConfig,
    HYV4VLForConditionalGeneration,
    HYV4VLIndexer,
    HYV4VLVisionConfig,
    HYV4VLVisionPatchEmbed,
)

from fsdp_turbo.models.hunyuan.hy4 import Hy4ForConditionalGeneration
from fsdp_turbo.models.hunyuan.hy4 import attention as hy4_attention
from fsdp_turbo.models.hunyuan.hy4.modeling_hy4 import _Hy4VisionPatchEmbed
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.config import OpsConfig


@pytest.fixture(autouse=True)
def isolate_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def test_patch_positions_and_gradients():
    config = HYV4VLVisionConfig(hidden_size=16, num_attention_heads=2, max_image_size=128, patch_size=16)
    reference = HYV4VLVisionPatchEmbed(config)
    candidate = _Hy4VisionPatchEmbed(config)
    candidate.load_state_dict(reference.state_dict())
    embeddings = torch.randn(1, 24, 16)
    expected = reference.interpolate_pos_encoding(embeddings, 4, 6)
    actual = candidate.interpolate_pos_encoding(embeddings, 4, 6)
    torch.testing.assert_close(actual, expected)
    expected.backward(embeddings)
    actual.backward(embeddings)
    torch.testing.assert_close(candidate.position_embedding.weight.grad, reference.position_embedding.weight.grad)


def _tiny_config():
    return HYV4VLConfig(
        image_token_id=1,
        video_token_id=2,
        text_config=dict(
            vocab_size=64,
            pad_token_id=0,
            bos_token_id=3,
            eos_token_id=4,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=3,
            num_attention_heads=2,
            n_routed_experts=4,
            num_experts_per_tok=2,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=16,
            index_n_heads=2,
            index_head_dim=16,
            index_topk=4,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            out_hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            patch_size=4,
            max_image_size=32,
        ),
    )


def test_ops_config_and_empty_override():
    config = _tiny_config()
    config.text_config.ops = OpsConfig(sparse_flash_attention="ascendc", sigmoid_gate=None)
    Hy4ForConditionalGeneration._from_config(config)
    config.text_config.update({"ops": {}, "use_sparse_flash_attn": True})
    model = Hy4ForConditionalGeneration._from_config(config, attn_implementation="eager")
    model(input_ids=torch.tensor([[3, 5, 6]]), use_cache=False)


def test_reject_packed_text_positions():
    config = _tiny_config()
    config.text_config.use_sparse_flash_attn = True
    model = Hy4ForConditionalGeneration._from_config(config)
    positions = torch.tensor([[[0, 1, 0, 1]]]).expand(4, -1, -1)
    with pytest.raises(ValueError, match="packed text"):
        model(input_ids=torch.tensor([[3, 5, 6, 7]]), position_ids=positions, use_cache=False)


def test_shared_layers_forward_last_full_indices(monkeypatch):
    config = _tiny_config()
    text = config.text_config
    text.num_hidden_layers = 4
    text.layer_types.append(text.layer_types[-1])
    text.mlp_layer_types.append("sparse")
    text.indexer_types = ["full", "shared", "shared", "full"]
    text.use_sparse_flash_attn = True
    text.ops = {"ihc_pre": "eager", "ihc_post": "eager"}
    model = Hy4ForConditionalGeneration._from_config(config, attn_implementation="eager")
    layers = model.model.language_model.layers
    seen = []
    for layer in layers:
        layer.self_attn.register_forward_hook(lambda module, args, output: seen.append(output[2]))
    for i in (0, 3):
        selected = torch.tensor([[[0], [0], [i // 3]]], dtype=torch.int32)
        monkeypatch.setattr(layers[i].self_attn.indexer, "forward", lambda *args, keys=selected: keys)
    model(input_ids=torch.tensor([[3, 5, 6]]), use_cache=False)
    assert seen[0] is seen[1] is seen[2]
    assert seen[0].shape == (1, 3, text.index_topk)
    assert seen[0].dtype == torch.int32 and (seen[0][..., 1:] == -1).all()
    assert seen[0][0, 2, 0] == 0 and seen[3][0, 2, 0] == 1


@pytest.mark.parametrize("projection", [None, "eager"])
def test_absorbed_mla_gradients(projection):
    torch.manual_seed(42)
    config = _tiny_config()
    reference = HYV4VLForConditionalGeneration._from_config(
        config, attn_implementation="eager", experts_implementation="eager"
    )
    config.text_config.use_sparse_flash_attn = True
    config.text_config.ops = OpsConfig(transpose_batch_matmul=projection)
    model = Hy4ForConditionalGeneration._from_config(
        config, attn_implementation="eager", experts_implementation="eager"
    )
    model.load_state_dict(reference.state_dict())
    x = torch.randn(2, 6, 32, requires_grad=True)
    mask = torch.zeros(2, 1, 6, 6).masked_fill(torch.ones(6, 6).triu(1).bool(), -torch.inf)
    positions = model.model.language_model.rotary_emb(x, torch.arange(6).view(1, 1, -1))

    def evaluate(network):
        attention = network.model.language_model.layers[0].self_attn
        out = attention(x, positions, mask)[0]
        return out, torch.autograd.grad(out.sum(), (x, attention.kv_b_proj.weight))

    torch.testing.assert_close(evaluate(model), evaluate(reference))


def test_indexer_preserves_fp32_head_weights():
    torch.manual_seed(42)
    config = _tiny_config()
    text = config.text_config
    text.index_topk = 1
    text.use_sparse_flash_attn = text.use_fused_lightning_indexer = True
    text.ops = {"lightning_indexer": "eager"}
    model = Hy4ForConditionalGeneration._from_config(config, attn_implementation="eager")
    decoder = model.model.language_model
    indexer = decoder.layers[0].self_attn.indexer
    reference = HYV4VLIndexer(text, 0)
    reference.load_state_dict(indexer.state_dict())
    hidden = torch.randn(2, 128, text.hidden_size, dtype=torch.bfloat16)
    query = torch.randn(2, 128, text.q_lora_rank, dtype=torch.bfloat16)
    positions = decoder.rotary_emb(hidden, torch.arange(128).view(1, 1, -1))
    mask = torch.ones(2, 128, 128, dtype=torch.bool).tril()
    for module in (indexer, reference):
        module.wq_b.bfloat16()
        module.wk.bfloat16()
    with patch.object(hy4_attention, "lightning_indexer", wraps=hy4_attention.lightning_indexer) as select:
        actual = indexer.select_topk(hidden, query, positions)
    select.assert_called_once()
    assert select.call_args.args[2].dtype == torch.float32
    torch.testing.assert_close(actual, reference(hidden, query, positions, mask, None))


def test_attention_uses_lightning_indexer():
    config = _tiny_config()
    text = config.text_config
    text.use_sparse_flash_attn = text.use_fused_lightning_indexer = True
    text.ops = {"lightning_indexer": "eager"}
    model = Hy4ForConditionalGeneration._from_config(config, attn_implementation="eager")
    decoder = model.model.language_model
    hidden = torch.randn(1, 3, text.hidden_size)
    positions = decoder.rotary_emb(hidden, torch.arange(3).view(1, 1, -1))
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool).tril()
    with patch.object(hy4_attention, "lightning_indexer", wraps=hy4_attention.lightning_indexer) as select:
        indices = decoder.layers[0].self_attn(hidden, positions, mask)[2]
    select.assert_called_once()
    assert indices.shape == (1, 3, text.index_topk)
    assert (indices[0, 0, 1:] == -1).all()


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"use_fused_lightning_indexer": True}, "use_sparse_flash_attn"),
        ({"ops": {"sigmoid_gate": "eager"}}, "use_sparse_flash_attn"),
        ({"ops": {"ihc_pre": "eager"}}, "ihc_pre and ihc_post"),
    ],
)
def test_incomplete_options(settings, message):
    config = _tiny_config()
    config.text_config.update(settings)
    with pytest.raises(ValueError, match=message):
        Hy4ForConditionalGeneration._from_config(config, attn_implementation="eager")


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"use_sparse_flash_attn": True, "ops": {"flash_attention": "eager"}},
        {
            "use_sparse_flash_attn": True,
            "use_fused_sfa_sink": True,
            "ops": {"transpose_batch_matmul": "eager", "sigmoid_gate": "eager"},
        },
        {
            "use_sparse_flash_attn": True,
            "use_fused_lightning_indexer": True,
            "use_fused_sfa_sink": True,
            "use_fused_mrope": True,
            "use_fused_clipped_swiglu": True,
            "use_fused_swiglu": True,
            "ops": {
                "flash_attention": "eager",
                "rms_norm": "eager",
                "ihc_pre": "eager",
                "ihc_post": "eager",
                "moe_gating_topk": "eager",
                "transpose_batch_matmul": "eager",
                "sigmoid_gate": "eager",
            },
        },
    ],
)
def test_multimodal_training_step(settings):
    torch.manual_seed(42)
    config = _tiny_config()
    options = {"attn_implementation": "eager", "experts_implementation": "eager"}
    reference = HYV4VLForConditionalGeneration._from_config(config, **options)
    config.text_config.update(settings)
    candidate = Hy4ForConditionalGeneration._from_config(config, **options)
    candidate.load_state_dict(reference.state_dict())
    tokens = torch.tensor([[3, 1, 1, 5, 6, 7, 4]])
    batch = dict(
        input_ids=tokens,
        mm_token_type_ids=tokens.eq(1).long(),
        attention_mask=torch.ones_like(tokens),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        pixel_values=torch.randn(4, 48),
        labels=torch.tensor([[-100, -100, -100, -100, 6, 7, 4]]),
        use_cache=False,
    )
    expected, actual = reference(**batch), candidate(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    initial = {name: tensor.detach().clone() for name, tensor in reference.named_parameters()}
    for model in (reference, candidate):
        torch.optim.SGD(model.parameters(), lr=0.01).step()
    for name, parameter in candidate.named_parameters():
        baseline = reference.get_parameter(name)
        if ".indexer." in name:
            assert baseline.grad is parameter.grad is None
            continue
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, baseline.grad)
        torch.testing.assert_close(parameter - initial[name], baseline - initial[name])
