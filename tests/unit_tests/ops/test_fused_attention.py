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

import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.flash_attention import flash_attention


def _reference_attention(query, key, value, atten_mask, scale):
    scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) * scale
    if atten_mask is not None:
        scores = scores.masked_fill(atten_mask, torch.finfo(torch.float32).min)
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def test_flash_attention_has_portable_eager():
    assert "eager" in registry._BACKEND_REGISTRY["flash_attention"]
    assert "flash_attention" not in registry._OPERATOR_REGISTRY


def test_npu_fusion_attention_cpu_matches_reference():
    torch.manual_seed(7)
    query = torch.randn(2, 3, 4, 5)
    key = torch.randn(2, 3, 6, 5)
    value = torch.randn(2, 3, 6, 5)

    output = flash_attention(query, key, value, 3, 'BNSD', scale=0.25)[0]

    expected = _reference_attention(query, key, value, None, 0.25)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_npu_fusion_attention_cpu_masks_true_positions():
    torch.manual_seed(11)
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 5, 4)
    value = torch.randn(1, 2, 5, 4)
    atten_mask = torch.zeros(1, 1, 3, 5, dtype=torch.bool)
    atten_mask[..., 1::2] = True

    output = flash_attention(query, key, value, 2, 'BNSD', atten_mask=atten_mask, scale=0.2)[0]

    expected = _reference_attention(query, key, value, atten_mask, 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    unmasked = flash_attention(query, key, value, 2, 'BNSD', scale=0.2)[0]
    assert not torch.allclose(output, unmasked)
