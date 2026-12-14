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

"""CPU regressions for the model-owned DeepSeek-V4 chunk-loss head."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.ops import registry


@pytest.fixture(name="small_model")
def _small_model(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config(
        {name: "eager" for name in ("rms_norm", "mhc_pre_sinkhorn", "mhc_post", "clipped_swiglu")}
    )
    torch.manual_seed(98)
    config = modeling.DeepseekV4Config(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        num_attention_heads=2,
        head_dim=8,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=1,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        sliding_window=4,
        partial_rotary_factor=0.5,
        hc_mult=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        num_hash_layers=0,
        num_nextn_predict_layers=0,
        use_fused_lightning_indexer=False,
        indexer_loss_coeff=0.0,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    return modeling.DeepseekV4ForCausalLM(config).train()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [1, 3, 64])
@pytest.mark.parametrize("ignored", ["none", "some", "all"])
def test_chunk_head_matches_dense_loss_and_gradients(dtype, chunk_size, ignored):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Preserve head loss normalization and gradients across chunk boundaries.
    Remarks: Include partially and fully ignored labels with a finite zero-loss reference.
    """
    torch.manual_seed(97)
    dense_head = torch.nn.Linear(8, 13, bias=False, dtype=dtype)
    chunk_head = modeling._DeepseekV4ChunkLossHead(deepcopy(dense_head), chunk_size)
    hidden = torch.randn(2, 7, 8, dtype=dtype, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    labels = torch.randint(13, (2, 7))
    if ignored == "some":
        labels[0, 1:5] = -100
        labels[1, -1] = -100
    elif ignored == "all":
        labels.fill_(-100)
    logits = dense_head(reference_hidden).float()
    expected = F.cross_entropy(logits.reshape(-1, 13), labels.reshape(-1), reduction="sum")
    expected = expected / labels.ne(-100).sum().clamp_min(1)
    actual = chunk_head(hidden, labels)
    (actual * 0.25).backward()
    (expected * 0.25).backward()
    assert torch.isfinite(actual)
    tolerance = {"rtol": 3e-2, "atol": 2e-3} if dtype == torch.bfloat16 else {"rtol": 2e-5, "atol": 2e-6}
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, **tolerance)
    torch.testing.assert_close(chunk_head.weight.grad, dense_head.weight.grad, **tolerance)


@pytest.mark.parametrize("chunk_size", [1, 3, 64])
@pytest.mark.parametrize("num_items_in_batch", [None, 31])
def test_model_chunk_loss_preserves_label_shift_parameters_and_inference(small_model, chunk_size, num_items_in_batch):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Match full model loss and gradients while preserving head identity and inference.
    Remarks: A tiny one-layer model validates the model integration, not only the loss helper.
    """
    reference = deepcopy(small_model)
    original_weight = small_model.lm_head.weight
    small_model.configure_chunk_loss(chunk_size)
    assert small_model.lm_head.weight is original_weight
    assert small_model.state_dict().keys() == reference.state_dict().keys()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1]])
    labels = input_ids.clone()
    labels[0, 2:4] = -100
    actual = small_model(input_ids, labels=labels, num_items_in_batch=num_items_in_batch)
    expected = reference(input_ids, labels=labels, num_items_in_batch=num_items_in_batch)
    assert actual.logits is None
    torch.testing.assert_close(actual.loss, expected.loss, rtol=2e-5, atol=2e-6)
    (actual.loss * 0.25).backward()
    (expected.loss * 0.25).backward()
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in small_model.named_parameters():
        expected_gradient = reference_parameters[name].grad
        assert (parameter.grad is None) == (expected_gradient is None), name
        if expected_gradient is not None:
            torch.testing.assert_close(parameter.grad, expected_gradient, rtol=3e-4, atol=3e-6, msg=name)
    with torch.no_grad():
        torch.testing.assert_close(small_model(input_ids).logits, reference(input_ids).logits, rtol=0, atol=0)


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5, "3"])
def test_chunk_loss_rejects_invalid_size_without_replacing_head(small_model, chunk_size):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Reject unsupported chunk sizes before modifying the model.
    Remarks: Booleans must not pass the positive-integer validation.
    """
    original_head = small_model.lm_head
    with pytest.raises(ValueError, match="positive integer"):
        small_model.configure_chunk_loss(chunk_size)
    assert small_model.lm_head is original_head
    assert not small_model.enable_chunk_loss


def test_chunk_loss_rejects_biased_head(small_model):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Fail explicitly when a biased output head cannot use chunk loss.
    Remarks: Keep the original head and disabled feature state on rejection.
    """
    small_model.lm_head = torch.nn.Linear(16, 32, bias=True)
    original_head = small_model.lm_head
    with pytest.raises(ValueError, match="bias-free"):
        small_model.configure_chunk_loss(3)
    assert small_model.lm_head is original_head
    assert not small_model.enable_chunk_loss
