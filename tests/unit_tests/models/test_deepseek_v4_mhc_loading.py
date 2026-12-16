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

"""Check the packaged CANN mHC post interface without a native installation."""

from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.ops import mhc, registry


def test_mhc_post_packaged_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the CANN argument order and gradient routing through autograd."""
    cann = Mock(spec=["mhc_post", "mhc_post_backward"])
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", cann)
    monkeypatch.setattr(registry, "register_op", lambda *args, **kwargs: lambda func: func)
    adapter = runpy.run_path(str(Path(mhc.__file__).with_name("mhc_ascendc.py")))

    inputs = (
        torch.randn(1, 2, 4, 8, requires_grad=True),
        torch.randn(1, 2, 4, 4, requires_grad=True),
        torch.randn(1, 2, 8, requires_grad=True),
        torch.randn(1, 2, 4, requires_grad=True),
    )
    gradients = tuple(torch.randn_like(tensor) for tensor in inputs)
    cann.mhc_post.return_value = torch.randn_like(inputs[0])
    cann.mhc_post_backward.return_value = gradients

    output = adapter["_MhcPostFunction"].apply(*inputs)
    cann.mhc_post.assert_called_once_with(*inputs)
    torch.testing.assert_close(output, cann.mhc_post.return_value)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    cann.mhc_post_backward.assert_called_once_with(upstream, *inputs)
    for tensor, gradient in zip(inputs, gradients, strict=True):
        torch.testing.assert_close(tensor.grad, gradient)
