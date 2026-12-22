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

"""Unit tests for disabling Step5 DSA auxiliary loss and freezing indexer gradients."""

from __future__ import annotations

import torch

from fsdp_turbo.models.step.step5 import Step5Config, Step5ForConditionalGeneration, Step5VLConfig


def _make_sparse_vl_config(*, enable_dsa_aux_loss: bool) -> Step5VLConfig:
    text = Step5Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=8,
        layer_types=["full_attention"],
        num_nextn_predict_layers=0,
        use_moe=False,
        sparse_config={
            "enabled": True,
            "apply_to_layer_types": ["full_attention"],
            "num_provider_groups": 2,
            "sparse_indexer_num_heads": 2,
            "proxy_dim": 8,
            "region_block_size": 4,
            "topk": 2,
        },
        use_dsa_all_select_fast_path=True,
        use_dsa_vectorized_aux_loss=True,
        use_dsa_hybrid_prefix_fast_path=True,
        enable_dsa_aux_loss=enable_dsa_aux_loss,
    )
    return Step5VLConfig(
        text_config=text.to_dict(),
        vision_config={
            "hidden_size": 16,
            "output_hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "image_size": 28,
            "patch_size": 14,
        },
    )


def test_enable_dsa_aux_loss_config_round_trip():
    assert Step5Config().enable_dsa_aux_loss is False
    for enabled in (False, True):
        cfg = _make_sparse_vl_config(enable_dsa_aux_loss=enabled)
        assert cfg.text_config.enable_dsa_aux_loss is enabled
        restored = Step5Config.from_dict(cfg.text_config.to_dict())
        assert restored.enable_dsa_aux_loss is enabled


def test_enable_dsa_aux_loss_false_skips_aux_loss_and_preserves_logits_short_and_long():
    torch.manual_seed(0)
    cfg_on = _make_sparse_vl_config(enable_dsa_aux_loss=True)
    cfg_off = _make_sparse_vl_config(enable_dsa_aux_loss=False)

    model_on = Step5ForConditionalGeneration(cfg_on).eval()
    model_off = Step5ForConditionalGeneration(cfg_off).eval()
    model_off.load_state_dict(model_on.state_dict())

    # prefix_limit = (topk=2 + 1) * region_size=4 = 12
    # Test both short (8 <= 12, all-select) and long (20 > 12, sparse tail).
    for seq_len in (8, 20):
        input_ids = torch.randint(0, 64, (2, seq_len))
        attention_mask = torch.ones((2, seq_len), dtype=torch.long)
        out_on = model_on(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        out_off = model_off(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        assert out_on.aux_loss is not None
        assert out_off.aux_loss is None
        torch.testing.assert_close(out_off.logits, out_on.logits, atol=0.0, rtol=0.0)


def test_enable_dsa_aux_loss_false_freezes_indexer_gradients_while_training_attention():
    torch.manual_seed(7)
    cfg_off = _make_sparse_vl_config(enable_dsa_aux_loss=False)
    model = Step5ForConditionalGeneration(cfg_off).train()

    for seq_len in (8, 20):
        model.zero_grad(set_to_none=True)
        input_ids = torch.randint(0, 64, (2, seq_len))
        labels = input_ids.clone()
        out = model(input_ids=input_ids, labels=labels, use_cache=False)
        assert out.aux_loss is None
        out.loss.backward()

        attn = model.model.layers[0].self_attn
        assert attn.q_proj.weight.grad is not None and attn.q_proj.weight.grad.abs().sum().item() > 0
        for name, param in attn.named_parameters():
            if name.startswith("sparse_indexer_"):
                assert param.grad is None, f"expected frozen gradient for {name} at seq_len={seq_len}"
