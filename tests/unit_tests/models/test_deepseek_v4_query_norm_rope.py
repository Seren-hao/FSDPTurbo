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

"""CPU regressions for Query RMSNorm caching and in-place partial RoPE."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4UnweightedRMSNorm,
    apply_rotary_pos_emb,
)

from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.ops import registry


@pytest.fixture(autouse=True)
def isolate_operator_backends(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"rms_norm": "eager", "partial_rope": "eager"})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
def test_query_norm_matches_reference_on_noncontiguous_input(dtype, eps):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Match unweighted Query RMSNorm outputs and input gradients.
    Remarks: CPU synthetic tensors; no checkpoint or dataset required.
    """
    torch.manual_seed(93)
    hidden = torch.randn(2, 2, 5, 16, dtype=dtype).transpose(1, 2).requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    norm = modeling._DeepseekV4QueryRMSNorm(eps=eps)
    output = norm(hidden)
    expected = DeepseekV4UnweightedRMSNorm(eps=eps)(reference_hidden)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
    assert not hidden.is_contiguous()
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=tolerance, atol=tolerance)


def test_query_norm_reuses_nonpersistent_unit_weight_and_refreshes_its_specification():
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Reuse unit scale across batches and refresh it for dtype or width changes.
    Remarks: Cache storage must not become a model parameter or checkpoint entry.
    """
    norm = modeling._DeepseekV4QueryRMSNorm()
    norm(torch.randn(1, 3, 2, 8))
    original_scale = norm._unit_weight
    norm(torch.randn(2, 7, 4, 8))
    assert norm._unit_weight is original_scale
    for dtype, width in [(torch.bfloat16, 8), (torch.bfloat16, 16), (torch.float32, 16)]:
        previous_scale = norm._unit_weight
        hidden = torch.randn(2, 3, 2, width, dtype=dtype)
        output = norm(hidden)
        assert norm._unit_weight is not previous_scale
        assert norm._unit_weight.dtype == dtype
        assert norm._unit_weight.shape == (width,)
        assert norm._unit_weight.device == hidden.device
        assert torch.equal(norm._unit_weight, torch.ones_like(norm._unit_weight))
        assert torch.isfinite(output).all()
    assert not dict(norm.named_parameters())
    assert "_unit_weight" in dict(norm.named_buffers())
    assert "_unit_weight" not in norm.state_dict()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_query_norm_inference_warmup_allows_training_backward(dtype):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: A serving warmup must not cache an inference tensor for later autograd.
    Remarks: The same cache is reused when training resumes.
    """
    torch.manual_seed(94)
    norm = modeling._DeepseekV4QueryRMSNorm()
    with torch.inference_mode():
        norm(torch.randn(1, 3, 2, 16, dtype=dtype))
    cached_scale = norm._unit_weight
    assert not torch.is_inference(cached_scale)
    hidden = torch.randn(2, 3, 2, 16, dtype=dtype, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    actual = norm(hidden)
    expected = DeepseekV4UnweightedRMSNorm()(reference_hidden)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    assert norm._unit_weight is cached_scale
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_inplace_query_rope_preserves_norm_gradients_and_storage(dtype, checkpointed):
    """
    Author: h00937484
    Date: 2026-12-13
    Description: Rotate fresh norm output in place without corrupting backward or recompute.
    Remarks: CPU eager backends; this does not validate the fused NPU kernel.
    """
    torch.manual_seed(95)
    hidden = torch.randn(2, 5, 2, 16, dtype=dtype, requires_grad=True)
    original_hidden = hidden.detach().clone()
    reference_hidden = hidden.detach().clone().requires_grad_()
    angles = torch.randn(1, 5, 4)
    cos, sin = angles.cos(), angles.sin()
    norm = modeling._DeepseekV4QueryRMSNorm()

    def normalize_and_rotate(activations):
        normalized = norm(activations)
        original_prefix = normalized[..., :8].detach().clone()
        output = modeling._apply_partial_query_rope(normalized, cos, sin)
        assert output.untyped_storage().data_ptr() == normalized.untyped_storage().data_ptr()
        assert torch.equal(output.transpose(1, 2)[..., :8], original_prefix)
        return output

    actual = (
        checkpoint(normalize_and_rotate, hidden, use_reentrant=False) if checkpointed else normalize_and_rotate(hidden)
    )
    expected = apply_rotary_pos_emb(DeepseekV4UnweightedRMSNorm()(reference_hidden).transpose(1, 2), cos, sin)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    assert torch.equal(hidden, original_hidden)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=tolerance, atol=tolerance)
