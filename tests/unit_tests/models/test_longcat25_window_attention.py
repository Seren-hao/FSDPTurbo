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

import pytest
import torch
from torch.nn import functional as F

from fsdp_turbo.models.longcat.longcat25.modeling_longcat25 import _window_attention


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_window_attention_matches_independent_windows(dtype):
    torch.manual_seed(17)
    query, key, value = torch.randn(3, 5, 2, 16, dtype=dtype).unbind()
    window = torch.tensor([0, 0, 1, 1, 1])
    actual = _window_attention(query, key, value, window)
    expected = torch.cat(
        [
            F.scaled_dot_product_attention(
                *(tensor[window == index].float().transpose(0, 1) for tensor in (query, key, value))
            ).transpose(0, 1)
            for index in (0, 1)
        ]
    )
    torch.testing.assert_close(actual.float(), expected, atol=torch.finfo(dtype).eps, rtol=torch.finfo(dtype).eps)
