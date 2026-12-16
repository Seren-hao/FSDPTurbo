"""Focused regressions for behavior affected by the operator migration."""

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.hf32_linear import hf32_linear
from fsdp_turbo.ops.rope import inplace_rope, partial_rope, rope_ascendc, rope_eager, rope_triton


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hf32_fallback_keeps_fp32_output_and_operand_gradients(dtype):
    registry.set_ops_backend_config({"hf32_linear": "eager"})
    x = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
    weight = torch.randn(5, 8, dtype=dtype, requires_grad=True)
    reference = F.linear(x.float(), weight.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = hf32_linear(x, weight)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    gradient = torch.randn_like(output)
    for actual, expected in zip(
        torch.autograd.grad(output, (x, weight), gradient),
        torch.autograd.grad(reference, (x, weight), gradient),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("inverse", [False, True])
def test_triton_rotation_preserves_output_and_shared_input_gradients(monkeypatch, rank, inverse):
    monkeypatch.setitem(registry._BACKEND_REGISTRY["inplace_rope"], "triton", {"cpu": rope_triton.inplace_rope})
    registry.set_ops_backend_config({"inplace_rope": "triton"})
    calls = []

    def native_rotation(value, cos, sin):
        calls.append(value.shape)
        return value.copy_(rope_eager.inplace_rope(value, cos.unsqueeze(-2), sin.unsqueeze(-2), interleaved=True))

    monkeypatch.setattr(rope_triton, "triton_inplace_rope", native_rotation)
    shape = (2, 5, 3, 12) if rank == 4 else (2, 5, 12)
    leaf = torch.randn(shape, requires_grad=True)
    cos, sin = torch.randn(5, 4), torch.randn(5, 4)
    expected = rope_eager.inplace_rope(leaf.clone(), cos, sin, interleaved=True, inverse=inverse)
    actual = inplace_rope(leaf.clone(), cos, sin, interleaved=True, inverse=inverse, inplace=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad((actual + leaf).sum(), leaf)[0],
        torch.autograd.grad((expected + leaf).sum(), leaf)[0],
    )
    assert len(calls) == 2


@pytest.mark.parametrize("rotary_available", [False, True])
def test_partial_rope_missing_triton_raises_without_switching_backend(monkeypatch, rotary_available):
    monkeypatch.setitem(registry._BACKEND_REGISTRY["partial_rope"], "triton", {"cpu": rope_triton.partial_rope})
    registry.set_ops_backend_config({"partial_rope": "triton"})

    def missing_kernel(*args, **kwargs):
        raise RuntimeError("Required rotary kernel unavailable")

    monkeypatch.setattr(rope_triton, "triton_inplace_rope", None)
    monkeypatch.setattr(rope_ascendc, "rope", rope_eager.rope if rotary_available else missing_kernel)
    leaf = torch.linspace(-2, 2, 320).reshape(2, 5, 2, 16).to(torch.bfloat16).requires_grad_()
    angles = torch.arange(20, dtype=torch.float32).reshape(5, 4) * 0.12345
    cos, sin = angles.cos(), angles.sin()
    with pytest.raises(RuntimeError, match="Triton RoPE requires mindspeed_ops"):
        partial_rope(leaf.clone(), cos, sin, inverse=True)


@pytest.mark.parametrize("layout", ["unbatched", "bsnd", "tnd"])
def test_vision_model_keeps_dtype_and_capacity_policy(monkeypatch, layout):
    from fsdp_turbo.models.deepseek.deepseek_v41 import vision
    from fsdp_turbo.ops.flash_attention import flash_attention

    registry.set_ops_backend_config({"flash_attention": "eager"})
    calls = []

    def record(*args, **kwargs):
        calls.append(args[0].shape[-1])
        return flash_attention(*args, **kwargs)

    monkeypatch.setattr(vision, "flash_attention", record)
    ends = (2, 5) if layout == "tnd" else None
    for width, dtype in (
        (512, torch.bfloat16),
        (4, torch.float32),
        (4, torch.float16),
        (513, torch.bfloat16),
        (512, torch.bfloat16),
    ):
        shape = (1, 5, 2, width) if layout == "bsnd" else (5, 2, width)
        tensors = [torch.randn(shape, dtype=dtype, requires_grad=True) for _ in range(3)]
        actual = vision._vision_attention(*tensors, sequence_ends=ends)
        axis = 1 if layout == "bsnd" else 0
        if ends:
            expected = torch.cat(
                [
                    torch.nn.functional.scaled_dot_product_attention(
                        *(t[start:end].transpose(0, 1) for t in tensors)
                    ).transpose(0, 1)
                    for start, end in zip((0,) + ends, ends)
                ]
            )
        else:
            expected = torch.nn.functional.scaled_dot_product_attention(
                *(t.transpose(axis, axis + 1) for t in tensors)
            ).transpose(axis, axis + 1)
        tolerance = 0.02 if dtype == torch.bfloat16 and width <= 512 else 0
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        gradient = torch.randn_like(actual)
        for result, reference in zip(
            torch.autograd.grad(actual, tensors, gradient), torch.autograd.grad(expected, tensors, gradient)
        ):
            torch.testing.assert_close(result, reference, rtol=tolerance, atol=tolerance)
    assert calls == [512, 512]


@pytest.mark.parametrize("key_length", [7, 11])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_bsnd_forward_backward(device, key_length):
    if device == "npu" and (
        not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != "npu"
    ):
        pytest.skip("Requires an Ascend device")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if device == "npu" else torch.float32
    inputs = tuple(
        torch.randn(2, 2, length, 64).transpose(1, 2).to(dtype).requires_grad_()
        for length in (7, key_length, key_length)
    )
    probe = torch.randn_like(inputs[0])
    query, key, value = (tensor.float().transpose(1, 2) for tensor in inputs)
    expected = (((query @ key.transpose(-2, -1)) * (64**-0.5)).softmax(-1) @ value).transpose(1, 2)
    expected_grads = torch.autograd.grad(expected, inputs, probe.float())
    tensors = tuple(tensor.detach().to(device).requires_grad_() for tensor in inputs)
    from fsdp_turbo.ops.flash_attention import flash_attention

    actual = flash_attention(*tensors, 2, "BSND", scale=64**-0.5)[0]
    gradients = torch.autograd.grad(actual, tensors, probe.to(device))
    tolerance = 0.02 if device == "npu" else 1e-5
    for result, reference in zip((actual, *gradients), (expected, *expected_grads), strict=True):
        torch.testing.assert_close(result.cpu().float(), reference.float(), rtol=tolerance, atol=tolerance)


def test_packed_attention_still_requires_matching_lengths():
    query, key = torch.randn(7, 2, 16), torch.randn(5, 2, 16)
    from fsdp_turbo.models.deepseek.deepseek_v41.vision import _vision_attention

    with pytest.raises(ValueError, match="identical"):
        _vision_attention(query, key, key, sequence_ends=(2, 7))


@pytest.mark.parametrize(
    "shape,ends",
    [
        ((2, 7, 2, 16), (7,)),
        ((7, 2, 16), ()),
        ((7, 2, 16), (0, 7)),
        ((7, 2, 16), (5, 4, 7)),
        ((7, 2, 16), (2, 6)),
        ((7, 16), None),
    ],
)
def test_invalid_layout_or_sequence_ends(shape, ends):
    from fsdp_turbo.models.deepseek.deepseek_v41.vision import _vision_attention

    tensor = torch.randn(shape)
    with pytest.raises(ValueError):
        _vision_attention(tensor, tensor, tensor, sequence_ends=ends)
