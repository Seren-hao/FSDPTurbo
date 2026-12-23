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
"""Offline numerical checks for the Qwen-Image 2.1 DiT."""

import json
import math
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fsdp_turbo.models.qwen.qwen_image21 import QwenImage21Config, QwenImage21DiT
from fsdp_turbo.models.qwen.qwen_image21 import modeling_qwenimage21 as modeling
from fsdp_turbo.models.qwen.qwen_image21.modeling_qwenimage21 import _qwenimage21_prefix_segments


@pytest.mark.parametrize(
    ("head_fields", "expected_heads"),
    [
        ({"num_attention_heads": 24}, 24),
        ({"n_head": 24}, 24),
        ({"num_attention_heads": 28, "n_head": 24}, 28),
        ({}, 32),
    ],
    ids=["canonical", "legacy", "canonical-takes-precedence", "default"],
)
def test_attention_head_config_round_trip(tmp_path, head_fields, expected_heads):
    """Load checkpoint JSON and verify local save_pretrained/from_pretrained round trips.

    Author: r00906025
    Date: 2026-12-14
    Description: Preserve attention head counts and save them under the canonical key.
    Remarks: Uses local configuration files without constructing a model.
    """
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(head_fields), encoding="utf-8")
    config = QwenImage21Config.from_json_file(config_path)
    assert config.num_attention_heads == expected_heads
    serialized = config.to_dict()
    assert serialized["num_attention_heads"] == expected_heads
    assert "n_head" not in serialized

    export_path = tmp_path / "saved"
    config.save_pretrained(export_path)
    saved = json.loads((export_path / "config.json").read_text(encoding="utf-8"))
    assert "n_head" not in saved
    assert saved.get("num_attention_heads", 32) == expected_heads
    restored = QwenImage21Config.from_pretrained(export_path, local_files_only=True)
    assert restored.num_attention_heads == expected_heads


@pytest.fixture(name="tiny_case")
def make_tiny_case():
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        config = QwenImage21Config(
            in_channels=4,
            out_channels=4,
            num_layers=1,
            num_attention_heads=1,
            attention_head_dim=8,
            context_in_dim=4,
            axes_dims_rope=(2, 2, 4),
            mlp_ratio=2,
        )
        model = QwenImage21DiT(config).double()
        inputs = {
            "hidden_states": torch.randn(1, 12, 4, dtype=torch.float64),
            "encoder_hidden_states": torch.randn(1, 5, 4, dtype=torch.float64),
            "timestep": torch.tensor([0.2], dtype=torch.float64),
            "img_shapes": [[(1, 2, 2), (1, 2, 4)]],
            # A condition image placeholder separates two text segments.
            "img_mask": torch.tensor([[False, False, True, False, False, True, True]]),
            "encoder_hidden_states_mask": torch.tensor([[True, False, True, True, True]]),
        }
    return model, inputs


def _rotate_reference(states, rotary):
    real, imaginary = states.float().unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack(
        (real * rotary.real - imaginary * rotary.imag, real * rotary.imag + imaginary * rotary.real), dim=-1
    )
    return rotated.flatten(-2).to(states.dtype)


@pytest.mark.parametrize(
    ("with_padding", "with_template"),
    [(False, False), (True, False), (True, True)],
    ids=["no-mask", "padding", "padding-and-template"],
)
@torch.no_grad()
def test_segmented_attention_matches_dense_reference(tiny_case, with_padding, with_template):
    """Compare segmented SDPA to dense masked softmax on one attention head.

    Author: r00906025
    Date: 2026-12-14
    Description: Compare block-causal visibility and rotary Q/K against a dense oracle.
    Remarks: CPU tensors with text, two condition blocks, and one target block.
    """
    model, _ = tiny_case
    attention = model.eval().transformer_blocks[0].attn
    image_ids = torch.tensor([-1, -1, 0, 0, 0, -1, -1, 1, 1, 2, 2, 2])
    segments = _qwenimage21_prefix_segments(image_ids, prefix_len=9)
    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(1, image_ids.numel(), 8, dtype=torch.float64, generator=generator)
    key_valid = torch.tensor([[True, False, True, True, True, False, True, True, True, True, True, True]])
    position = torch.arange(image_ids.numel())
    quarter_turns = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64)
    rotary = quarter_turns[(position[:, None] + torch.arange(4)) % 4]
    template = None
    if with_template:
        template = tuple(torch.randn(1, 2, 1, 8, dtype=torch.float64, generator=generator) for _ in range(2))

    actual = attention(
        hidden,
        rotary_emb=rotary,
        segments=segments,
        key_valid=key_valid if with_padding else None,
        template_kv=template,
    )

    same_image = (image_ids[:, None] >= 0) & (image_ids[:, None] == image_ids[None, :])
    allowed = (position[:, None] >= position[None, :]) | same_image
    if with_padding:
        allowed = allowed & key_valid

    query = _rotate_reference(attention.norm_q(attention.to_q(hidden)), rotary)
    key = _rotate_reference(attention.norm_k(attention.to_k(hidden)), rotary)
    value = attention.to_v(hidden)
    if template is not None:
        template_key, template_value = template
        key = torch.cat((template_key.squeeze(2), key), dim=1)
        value = torch.cat((template_value.squeeze(2), value), dim=1)
        allowed = torch.cat((torch.ones(image_ids.numel(), template_key.shape[1], dtype=torch.bool), allowed), dim=-1)
    logits = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
    weights = logits.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
    expected = attention.to_out[0](weights @ value)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


@torch.no_grad()
def test_joint_image_metadata_and_rotary_coordinates(tiny_case):
    """Check image block IDs, the target mask and RoPE against explicit coordinates.

    Author: r00906025
    Date: 2026-12-14
    Description: Compare block indices and rotary phases to explicit expected values.
    Remarks: Uses a 2-by-2 condition grid and an asymmetric 2-by-4 target grid.
    """
    model, inputs = tiny_case
    expected_ids = torch.tensor([-1, -1, 0, 0, 0, 0, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1])
    image_positions = expected_ids >= 0
    image_shapes = inputs["img_shapes"][0]
    block_ids, target_mask = model.build_token_metadata(image_positions, image_shapes)
    torch.testing.assert_close(block_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(target_mask, expected_ids == 1, rtol=0, atol=0)

    frame = [0, 1, 2, 2, 2, 2, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6]
    rows = [0, 1, -1, -1, 0, 0, 4, 5, -1, -1, -1, -1, 0, 0, 0, 0]
    columns = [0, 1, -1, 0, -1, 0, 4, 5, -2, -1, 0, 1, -2, -1, 0, 1]
    coordinates = torch.tensor([frame, rows, columns, columns], dtype=torch.float32).T
    angles = coordinates * torch.tensor([1.0, 1.0, 1.0, 0.01])
    expected = torch.complex(angles.cos(), angles.sin())
    actual = model.pos_embed(image_shapes, image_positions, device=torch.device("cpu"))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("with_template", [False, True], ids=["no-template", "template"])
@torch.no_grad()
def test_prefix_cache_decode_matches_full_forward(tiny_case, with_template):
    """Reuse the prefix cache after changing target latents and the denoising time.

    Author: r00906025
    Date: 2026-12-14
    Description: Compare cached and uncached evaluation and check actual cache use.
    Remarks: Uses padded text and optional prepended template keys.
    """
    model, inputs = tiny_case
    model.eval()
    prefix_tokens, target_tokens = 8, 8
    generator = torch.Generator().manual_seed(7)
    if with_template:
        inputs["template_kv_cache"] = {
            "block_0": tuple(torch.randn(1, 3, 1, 8, dtype=torch.float64, generator=generator) for _ in range(2))
        }
    cache = [{}]
    prefill = model(**inputs, kv_cache=cache)
    torch.testing.assert_close(prefill, model(**inputs), rtol=1e-9, atol=1e-10)
    assert set(cache[0]) == {"key", "value"}
    for tensor in cache[0].values():
        assert tensor.shape == (1, prefix_tokens, 1, 8)
    saved_cache = {key: tensor.clone() for key, tensor in cache[0].items()}

    condition = inputs["hidden_states"][:, :-target_tokens]
    new_target = torch.randn(1, target_tokens, 4, dtype=torch.float64, generator=generator)
    next_inputs = dict(
        inputs, hidden_states=torch.cat((condition, new_target), dim=1), timestep=inputs["timestep"].new_tensor([0.7])
    )
    decode_lengths = []

    def record_decode_lengths(_module, _args, kwargs):
        decode_lengths.append((kwargs["hidden_states"].shape[1], kwargs["rotary_emb"].shape[0]))

    with model.transformer_blocks[0].attn.register_forward_pre_hook(record_decode_lengths, with_kwargs=True):
        decoded = model(**next_inputs, kv_cache=cache)
    assert decode_lengths == [(target_tokens, target_tokens)]
    expected = model(**next_inputs)[:, prefix_tokens:]
    torch.testing.assert_close(decoded, expected, rtol=1e-9, atol=1e-10)
    for key, tensor in saved_cache.items():
        torch.testing.assert_close(cache[0][key], tensor, rtol=0, atol=0)

    changed_text = next_inputs["encoder_hidden_states"].clone()
    changed_text[:, 1] = torch.randn(1, 4, dtype=torch.float64, generator=generator)
    changed_inputs = dict(next_inputs, encoder_hidden_states=changed_text)
    torch.testing.assert_close(model(**changed_inputs)[:, prefix_tokens:], expected, rtol=1e-9, atol=1e-10)

    modified_cache = [dict(saved_cache, value=saved_cache["value"] + 1)]
    assert not torch.allclose(model(**next_inputs, kv_cache=modified_cache), decoded)


def test_gradient_checkpointing_matches_forward_and_gradients(tiny_case):
    """Check recompute execution and compare outputs and all used gradients.

    Author: r00906025
    Date: 2026-12-14
    Description: Compare forward and backward with activation checkpointing on and off.
    Remarks: One training block, with gradients taken for model parameters and latent/text inputs.
    """
    model, inputs = tiny_case
    model.train()
    differentiable_inputs = tuple(inputs[key].requires_grad_() for key in ("hidden_states", "encoder_hidden_states"))
    grad_targets = (*model.parameters(), *differentiable_inputs)
    expected = model(**inputs)
    expected_grads = torch.autograd.grad(expected.square().mean(), grad_targets)

    calls = []
    with model.transformer_blocks[0].register_forward_pre_hook(lambda *_: calls.append(True)):
        actual = model(**inputs, use_gradient_checkpointing=True)
        assert len(calls) == 1
        actual_grads = torch.autograd.grad(actual.square().mean(), grad_targets)

    assert len(calls) == 2
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-10)


@pytest.fixture(name="packed_case")
def make_packed_case(tiny_case):
    model, _ = tiny_case
    generator = torch.Generator().manual_seed(13)
    samples = []
    for text_length, (height, width), sigma in ((3, (2, 2), 0.2), (5, (2, 4), 0.8)):
        image_length = height * width
        samples.append(
            {
                "hidden_states": torch.randn(1, image_length, 4, dtype=torch.float64, generator=generator),
                "encoder_hidden_states": torch.randn(1, text_length, 4, dtype=torch.float64, generator=generator),
                "timestep": torch.tensor([sigma], dtype=torch.float64),
                "img_shapes": [[(1, height, width)]],
                "img_mask": torch.tensor([[False] * text_length + [True] * (image_length // 4)]),
            }
        )
    packed = {
        key: torch.cat([sample[key] for sample in samples], dim=dim)
        for key, dim in (("hidden_states", 1), ("encoder_hidden_states", 1), ("timestep", 0))
    }
    packed.update(img_shapes=[sample["img_shapes"][0] for sample in samples], img_mask=None, cu_seqlens=[0, 7, 20])
    return model, samples, packed


@pytest.mark.parametrize("causal_condition", [True, False])
@pytest.mark.parametrize("recompute", [True, False])
def test_packing_matches_separate_predictions_and_gradients(packed_case, causal_condition, recompute):
    model, samples, packed = packed_case
    model.causal_condition = causal_condition
    expected = torch.cat([model(**sample)[:, -sample["hidden_states"].shape[1] :] for sample in samples], dim=1)
    actual = model(**packed, use_gradient_checkpointing=recompute)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.square().mean(), tuple(model.parameters())),
        torch.autograd.grad(expected.square().mean(), tuple(model.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad)


@torch.no_grad()
def test_packing_isolates_samples_in_both_directions(packed_case):
    model, _, packed = packed_case
    expected = model(**packed)
    for image_slice, text_slice, sample, unchanged in (
        (slice(0, 4), slice(0, 3), 0, slice(4, None)),
        (slice(4, None), slice(3, None), 1, slice(0, 4)),
    ):
        changed = dict(
            packed, **{name: packed[name].clone() for name in ("hidden_states", "encoder_hidden_states", "timestep")}
        )
        changed["hidden_states"][:, image_slice] += 3
        changed["encoder_hidden_states"][:, text_slice] -= 5
        changed["timestep"][sample] = 0.45
        result = model(**changed)
        assert not torch.allclose(result[:, image_slice], expected[:, image_slice])
        torch.testing.assert_close(result[:, unchanged], expected[:, unchanged], rtol=0, atol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"cu_seqlens": [1, 7, 20]},
        {"cu_seqlens": [False, 7, 20]},
        {"cu_seqlens": []},
        {"timestep": torch.ones(1)},
        {"hidden_states": torch.ones(2, 12, 16)},
        {"cu_seqlens": [0, 4, 20]},
        {"cu_seqlens": [0, 7, 21]},
        {"cu_seqlens": [0, 7.0, 20]},
        {"cu_seqlens": [0, 7, 7]},
        {"kv_cache": [{}]},
        {"img_shapes": [[(1, 2, 2), (1, 2, 2)], [(1, 2, 4)]]},
        {"encoder_hidden_states_mask": torch.ones(1, 8, dtype=torch.bool)},
    ],
)
def test_packing_rejects_incompatible_inputs(packed_case, overrides):
    model, _, packed = packed_case
    with pytest.raises(ValueError, match="Packed T2I"):
        model(**(packed | overrides))


def test_rope_avoids_complex_indexing():
    """Emulate the NPU index dtype restriction and compare with complex table lookups."""

    class RejectComplexIndex(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.index.Tensor and args[0].is_complex():
                raise AssertionError("NPU indexing requires a real-valued RoPE table")
            return func(*args, **(kwargs or {}))

    rope = modeling.QwenImage21Rope(10000, [2, 2, 4])
    mask = torch.tensor([False, True, True, True, True])
    frame, height, width = rope.freqs
    expected = torch.cat([frame[[0, 1, 1, 1, 1]], height[[0, -1, -1, 0, 0]], width[[0, -1, 0, -1, 0]]], dim=-1)
    with RejectComplexIndex():
        actual = rope([(1, 2, 2)], mask, torch.device("cpu"))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rope_position_boundaries():
    """Accept the last positive and first negative coordinates, and reject overflow."""
    rope = modeling.QwenImage21Rope(10000, [2, 2, 2])
    device = torch.device("cpu")
    for text_length in (8191, 8192):
        mask = torch.arange(text_length + 4) >= text_length
        if text_length == 8191:
            result = rope([(1, 2, 2)], mask, device)
            torch.testing.assert_close(result[-1, 0], rope.freqs[0][8191, 0])
        else:
            with pytest.raises(ValueError, match="8192"):
                rope([(1, 2, 2)], mask, device)

    result = rope([(1, 1, 2048)], torch.ones(2048, dtype=torch.bool), device)
    torch.testing.assert_close(result[0, 2], rope.freqs[2][-1024, 0])
    with pytest.raises(ValueError, match="-1024"):
        rope([(1, 2049, 1)], torch.ones(2049, dtype=torch.bool), device)


@pytest.mark.parametrize(
    ("shapes", "message"),
    [([[(2, 2, 2)]], "single-frame"), ([[(1, 0, 2)]], "positive"), ([[(1, 3, 3)]], "divisible by 4")],
)
def test_unpacked_rejects_invalid_grid(tiny_case, shapes, message):
    model, inputs = tiny_case
    with pytest.raises(ValueError, match=message):
        model(**(inputs | {"img_shapes": shapes}))


@pytest.mark.parametrize("missing", ["controlnet", "control_context"])
def test_controlnet_requires_context(tiny_case, missing):
    model, inputs = tiny_case
    controls = {"controlnet": torch.nn.Identity(), "control_context": torch.ones(1)}
    controls.pop(missing)
    with pytest.raises(ValueError, match="provided together"):
        model(**inputs, **controls)


@pytest.fixture(name="review_case")
def make_review_case(tiny_case):
    model, inputs = tiny_case
    config = QwenImage21Config(**(model.config.to_dict() | {"num_layers": 3}))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = QwenImage21DiT(config).double()
    return model, inputs


@torch.no_grad()
def test_rejects_incomplete_prefix_cache(review_case):
    model, inputs = review_case
    cache = [{}, {}, {}]
    prefill = model(**inputs, kv_cache=cache)
    torch.testing.assert_close(model(**inputs, kv_cache=cache), prefill[:, -8:])
    for layer, incomplete in (
        (0, {}),
        (2, {}),
        (1, {"key": cache[1]["key"]}),
        (1, dict(cache[1], value=cache[1]["value"][:, :1])),
    ):
        interrupted = cache.copy()
        interrupted[layer] = incomplete
        with pytest.raises(ValueError, match="prefill again"):
            model(**inputs, kv_cache=interrupted)


@pytest.mark.parametrize("packed", [False, True])
def test_checkpoint_offload_respects_retained_layers(review_case, packed_case, packed):
    """Check the exact checkpointed blocks and compare output and gradient in both paths."""
    model, inputs = review_case
    if packed:
        _, _, inputs = packed_case
    expected = model(**inputs)
    expected_grad = torch.autograd.grad(expected.square().mean(), model.img_in.weight)[0]
    for enabled, offload, keep, count in (
        (True, True, 1, 2),
        (False, True, 1, 2),
        (True, False, 1, 2),
        (False, True, 3, 0),
        (False, True, 0, 3),
    ):
        with (
            patch.object(modeling, "checkpoint", wraps=modeling.checkpoint) as checkpoint_calls,
            patch.object(torch.autograd.graph, "save_on_cpu", wraps=torch.autograd.graph.save_on_cpu) as offload_calls,
        ):
            actual = model(
                **inputs,
                use_gradient_checkpointing=enabled,
                use_gradient_checkpointing_offload=offload,
                keep_activations_last_blocks=keep,
            )
            assert [call.args[0] for call in checkpoint_calls.call_args_list] == list(model.transformer_blocks)[:count]
            assert offload_calls.call_count == (count if offload else 0)
            actual_grad = torch.autograd.grad(actual.square().mean(), model.img_in.weight)[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)
