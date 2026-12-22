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

from unittest.mock import patch

import pytest
import torch

from fsdp_turbo.fsdp_turbo_config import QuantizeConfig
from fsdp_turbo.quantization import apply_quantization_plan


@pytest.mark.parametrize("mode", ["rowwise", "blockwise"])
def test_fp8_expert_conversion(mode: str) -> None:
    """Select fused experts by path and leave backend selection to torchao-ascend."""
    pytest.importorskip("torchao_ascend")
    from torchao.fp8 import FP8GMM

    model = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for expert in model:
        expert.gate_up_proj = torch.nn.Parameter(torch.randn(2, 256, 128))
        expert.down_proj = torch.nn.Parameter(torch.randn(2, 128, 128))
        expert.act_fn = torch.nn.SiLU()
    plan = QuantizeConfig(
        quant_recipe=mode,
        converters=[f"quantize.moe.fp8_{mode}"],
        quant_apply_modules=["{*}"],
        quant_ignored_modules=["1"],
    )
    apply_quantization_plan(model, plan)
    assert isinstance(model[0], FP8GMM) and not isinstance(model[1], FP8GMM)
    assert model[0]._quant_config.recipe == mode
    assert model[0]._quant_config.backend is None


@pytest.mark.parametrize("recipe", ["rowwise", "blockwise"])
def test_fp8_grouped_matmul_padding(recipe: str) -> None:
    """Check expert boundaries, zero rows and backward without per-expert slice gradients."""
    pytest.importorskip("torchao_ascend")
    from torchao_ascend.features.training.fp8 import fp8_gmm

    alignment = 128
    counts = torch.tensor([0, 3, 0, alignment, 1, 0])
    x = torch.randn(alignment + 4, 4, requires_grad=True)
    weights = torch.randn(len(counts), 2, 4, requires_grad=True)
    if recipe == "blockwise":
        grouped_matmul = fp8_gmm._blockwise_gmm
        rows = torch.cat([torch.arange(3), torch.arange(alignment, 2 * alignment + 1)])
        expected = x.new_zeros(3 * alignment, 4)
        expected[rows] = x.detach()
        expected_ends = [0, alignment, alignment, 2 * alignment, 3 * alignment, 3 * alignment]
        target = "torchao.prototype.moe_training.blockwise_fp8.grouped_mm._to_fp8_blockwise_then_scaled_grouped_mm"
    else:
        grouped_matmul = fp8_gmm._rowwise_gmm
        expected = x.detach()
        expected_ends = counts.cumsum(0).tolist()
        target = "torchao.prototype.moe_training.fp8_grouped_mm._to_fp8_rowwise_then_scaled_grouped_mm"

    def project(padded, weight, ends, **kwargs):
        torch.testing.assert_close(padded, expected)
        assert ends.dtype == torch.int32
        assert ends.tolist() == expected_ends
        assert not kwargs["pad_token_groups_for_grouped_mm"]
        assert weight.mT.is_contiguous()
        return padded @ weight.sum(0)

    with patch.object(fp8_gmm, "_require_fp8_patch"), patch(target, side_effect=project):
        y = grouped_matmul(x, counts, weights)
    ref = x @ weights.sum(0).T
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(y)
    with torch.autograd.profiler.profile(use_cpu=True) as trace:
        grads = torch.autograd.grad(y, (x, weights), dy)
    torch.testing.assert_close(grads, torch.autograd.grad(ref, (x, weights), dy))
    assert not any(event.name == "aten::slice_backward" for event in trace.function_events)


def test_rowwise_grouped_matmul_weight_layout() -> None:
    """Compare transposed weight views with contiguous [E, K, N] weights."""
    pytest.importorskip("torchao_ascend")
    from torchao_ascend.features.training.fp8 import fp8_gmm

    device = torch.accelerator.current_accelerator()
    if device is None or device.type != "npu" or not torch.accelerator.is_available():
        pytest.skip("Requires an NPU with FP8 grouped matmul")
    from torchao.prototype.moe_training.fp8_grouped_mm import _to_fp8_rowwise_then_scaled_grouped_mm

    counts = torch.tensor([0, 5, 0, 65, 1, 0], device=device)
    x = torch.randn(71, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(6, 128, 256, device=device, dtype=x.dtype, requires_grad=True)
    actual = fp8_gmm._rowwise_gmm(x, counts, weights)
    expected = _to_fp8_rowwise_then_scaled_grouped_mm(
        x,
        weights.mT.contiguous(),
        counts.cumsum(0, dtype=torch.int32),
        out_dtype=x.dtype,
        pad_token_groups_for_grouped_mm=False,
    )
    grad = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weights), grad), torch.autograd.grad(expected, (x, weights), grad)
    )


def test_blockwise_grouped_matmul_empty_experts() -> None:
    """Compare repeated NPU group boundaries with independently padded nonempty experts."""
    pytest.importorskip("torchao_ascend")
    from torchao_ascend.features.training.fp8 import fp8_gmm

    device = torch.accelerator.current_accelerator()
    if device is None or device.type != "npu" or not torch.accelerator.is_available():
        pytest.skip("Requires an NPU with FP8 grouped matmul")
    from torchao.prototype.moe_training.blockwise_fp8.grouped_mm import _to_fp8_blockwise_then_scaled_grouped_mm
    from torchao.quantization.quantize_.common import KernelPreference

    counts = [0, 3, 0, 128, 1, 0]
    x = torch.randn(sum(counts), 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(len(counts), 128, 256, device=device, dtype=x.dtype, requires_grad=True)
    actual = fp8_gmm._blockwise_gmm(x, torch.tensor(counts, device=device), weights)

    outputs = []
    end = torch.tensor([128], device=device, dtype=torch.int32)
    for tokens, weight in zip(x.split(counts), weights.unbind()):
        if tokens.shape[0] == 0:
            continue
        padded = torch.nn.functional.pad(tokens, (0, 0, 0, 128 - tokens.shape[0]))
        output = _to_fp8_blockwise_then_scaled_grouped_mm(
            padded,
            weight.unsqueeze(0).mT,
            end,
            out_dtype=x.dtype,
            pad_token_groups_for_grouped_mm=False,
            kernel_preference=KernelPreference.NPU,
        )
        outputs.append(output[: tokens.shape[0]])
    expected = torch.cat(outputs)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    dx, dw = torch.autograd.grad(actual, (x, weights), grad)
    ref_dx, ref_dw = torch.autograd.grad(expected, (x, weights), grad)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dw, ref_dw)
    assert torch.count_nonzero(dw[[0, 2, 5]]).item() == 0
