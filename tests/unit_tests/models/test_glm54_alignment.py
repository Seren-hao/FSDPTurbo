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

"""Regression tests for GLM54 latent-space training attention."""

import unittest

import torch

from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig

from fsdp_turbo.models.glm.glm54.modeling_glm54 import (
    Glm54Attention, Glm54Indexer, Glm54MoE, _absorbed_selected_attention,
)
from fsdp_turbo.rl_accelerate.router_replay.router_replay import (
    RouterReplayController, _RouterForwardWrapper, _RouterTarget,
)


class TestGlm54Alignment(unittest.TestCase):
    """Compare the latent formulation and its gradients with expanded K/V."""

    def test_loop_pv_rounding(self):
        generator = torch.Generator().manual_seed(54)
        def sample(width, length, heads=0):
            shape = (1, length, heads, width) if heads else (1, length, width)
            return torch.randn(shape, generator=generator, dtype=torch.bfloat16, requires_grad=True)

        q, qr, k, kr = sample(16, 3, 2), sample(4, 3, 2), sample(16, 260), sample(4, 260)
        mask = torch.zeros(1, 1, 3, 260, dtype=torch.bool)
        mask[:, :, 0] = True
        ids = torch.arange(129, -1, -1).expand(1, 3, -1).clone()
        ids[:, 1, :128] = -1
        mask[:, :, 1, 2:130] = True
        args = (q, qr, k, kr, mask, 0.25, True)
        ref = _absorbed_selected_attention(*args)
        out = _absorbed_selected_attention(*args, loop_indices=ids)
        self.assertTrue(torch.isfinite(out[0]).all())
        self.assertEqual(out[0][:, 0].count_nonzero().item(), 0)
        scores = torch.cat((q, qr), -1).float() @ torch.cat((k, kr), -1).float().transpose(-1, -2) * 0.25
        weights = (scores[:, 2] - scores[:, 2, :, 2:130].amax(-1, keepdim=True)).exp()
        expected = (weights.bfloat16().float() @ k.float()) / weights.sum(-1, keepdim=True)
        torch.testing.assert_close(out[0][:, 2], expected.bfloat16(), rtol=0, atol=0)
        for x, y in zip(ref[1:], out[1:]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        grad = torch.randn(out[0].shape, dtype=torch.bfloat16, generator=generator)
        before = torch.autograd.grad(ref[0], args[:4], grad)
        after = torch.autograd.grad(out[0], args[:4], grad)
        for x, y in zip(before, after):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_dual_bank_gradients(self):
        generator = torch.Generator().manual_seed(54)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=generator, requires_grad=True)

        query, rotary = sample(2, 5, 3, 4), sample(2, 5, 3, 2)
        prefix, current = sample(2, 5, 6), sample(2, 5, 6)
        prefix_rope, current_rope = sample(2, 5, 2), sample(2, 5, 2)
        weight = sample(3, 7, 6)
        inputs = query, rotary, prefix, current, prefix_rope, current_rope, weight
        latent = torch.cat((prefix, current), 1)
        rope = torch.cat((prefix_rope, current_rope), 1)
        dist = torch.arange(5)[:, None] - torch.arange(5)
        mask = torch.cat(((dist < 0) | (dist == 2), (dist < 0) | (dist >= 2)), -1)
        mask = mask.expand(2, 1, 5, 10).clone()
        mask[1, :, 3, 0] = True
        expanded = torch.einsum("bkr,hdr->bkhd", latent, weight)
        scores = torch.einsum("bshd,bkhd->bshk", query, expanded[..., :4])
        scores = scores + torch.einsum("bshd,bkd->bshk", rotary, rope)
        scores = (scores * 0.25).masked_fill(mask.transpose(1, 2), -torch.inf)
        expected = torch.einsum("bshk,bkhd->bshd", scores.softmax(-1), expanded[..., 4:])
        grad = torch.randn(expected.shape, dtype=expected.dtype, generator=generator)
        reference = torch.autograd.grad(expected, inputs, grad, retain_graph=True)
        for stats in (False, True):
            absorbed = torch.einsum("bshd,hdr->bshr", query, weight[:, :4])
            context, maximum, total = _absorbed_selected_attention(
                absorbed, rotary, latent, rope, mask, 0.25, stats
            )
            actual = torch.einsum("bshr,hvr->bshv", context, weight[:, 4:])
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
            if stats:
                peak = scores.amax(-1, keepdim=True)
                torch.testing.assert_close(maximum, peak.transpose(2, 3))
                torch.testing.assert_close(total, (scores - peak).exp().sum(-1).unsqueeze(2))
            grads = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
            for observed, target in zip(grads, reference):
                torch.testing.assert_close(observed, target, atol=1e-10, rtol=1e-10)

    def test_masked_rows_and_autocast(self):
        query = torch.ones(1, 3, 2, 4, requires_grad=True)
        latent = torch.randn(1, 3, 4, requires_grad=True)
        mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
        mask[:, :, 1:] = False
        with torch.autocast("cpu", dtype=torch.bfloat16):
            context, _, _ = _absorbed_selected_attention(
                query, query[..., :2], latent, latent[..., :2], mask, 0.5, False
            )
        self.assertEqual(context.dtype, torch.float32)
        torch.testing.assert_close(context[:, 0], torch.zeros_like(context[:, 0]))
        context.sum().backward()
        self.assertTrue(torch.isfinite(latent.grad).all())
        self.assertTrue(torch.isfinite(query.grad).all())
        torch.testing.assert_close(query.grad[:, 0], torch.zeros_like(query.grad[:, 0]))


class TestGlm54Rounding(unittest.TestCase):
    """Verify the inference rounding boundaries and their training gradients."""

    def setUp(self):
        torch.manual_seed(54)
        self.config = GlmLoopTextConfig(
            hidden_size=64, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
            index_n_heads=4, q_lora_rank=32, routed_scaling_factor=2.5, n_shared_experts=1,
        )
        self.config._experts_implementation = "grouped_mm"

    def test_index_projection(self):
        for dtype in (torch.float32, torch.bfloat16):
            indexer = Glm54Indexer(self.config, 0).to(dtype)
            x = torch.randn(1, 7, 64, dtype=torch.bfloat16, requires_grad=True)
            weight = indexer.weights_proj.weight
            actual = indexer._project_weights(x)
            expected = torch.nn.functional.linear(x.float(), weight.float()).bfloat16().float()
            self.assertTrue(torch.equal(actual, expected))
            grad = torch.randn_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (x, weight), grad),
                torch.autograd.grad(expected, (x, weight), grad),
            )

    def test_expert_combine(self):
        moe = Glm54MoE(self.config).bfloat16()
        with torch.no_grad():
            for param in moe.parameters():
                param.normal_(std=0.1)
        x = torch.randn(1, 7, 64, dtype=torch.bfloat16, requires_grad=True)
        target = _RouterTarget("mlp", 0, 0, 4)
        controller = RouterReplayController([target], 1, num_experts=4)
        wrapped = _RouterForwardWrapper(moe, controller, target)
        for replay in (False, True):
            logits = torch.nn.functional.linear(x.reshape(-1, 64).float(), moe.gate.weight.float())
            scores = logits.sigmoid()
            ids = scores.topk(2, sorted=False).indices
            if replay:
                ids = (ids + 1) % 4
                controller.set_routed_experts(ids.reshape(1, 7, 1, 2))
            actual = wrapped(x)
            selected = scores.gather(1, ids)
            probs = (selected / selected.sum(-1, keepdim=True)).bfloat16().float()
            routed = moe.experts(x.view(-1, 64), ids, probs).view_as(x)
            expected = routed * 2.5 + moe.shared_experts(x)
            self.assertTrue(torch.equal(actual, expected))
            targets = (x, moe.gate.weight, moe.experts.down_proj)
            grad = torch.randn_like(actual)
            got = torch.autograd.grad(actual, targets, grad)
            self.assertTrue(all(t.isfinite().all() and t.norm() > 0 for t in got))
            torch.testing.assert_close(got, torch.autograd.grad(expected, targets, grad))
        self.assertEqual(controller.resolve_count, 1)


class TestGlm54Projections(unittest.TestCase):
    """Check merged A projection and the four-rank output reduction."""

    def setUp(self):
        torch.manual_seed(123)
        cfg = GlmLoopTextConfig(
            hidden_size=64, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32,
            kv_lora_rank=16, qk_nope_head_dim=16, v_head_dim=16, index_n_heads=4,
        )
        self.attn = Glm54Attention(cfg, 0).bfloat16()

    def test_merged_a(self):
        a = self.attn
        x = torch.randn(2, 7, 64, dtype=torch.bfloat16, requires_grad=True)
        q, kv = a.q_a_proj.weight, a.kv_a_proj_with_mqa.weight
        actual = a._project_qkv_a(x)
        expected = torch.nn.functional.linear(x, torch.cat((q, kv))).split((q.size(0), kv.size(0)), -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grads = tuple(torch.randn_like(y) for y in actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (x, q, kv), grads),
            torch.autograd.grad(expected, (x, q, kv), grads),
        )
        a.align_qkv_a = False
        torch.testing.assert_close(a._project_qkv_a(x), (a.q_a_proj(x), a.kv_a_proj_with_mqa(x)))

    def test_output_reduction(self):
        a = self.attn
        x = torch.randn(2, 7, 64, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
        w = a.o_proj.weight
        actual = a._project_output(x)
        p, q, r, s = [torch.nn.functional.linear(u, v) for u, v in zip(x.chunk(4, -1), w.chunk(4, 1))]
        expected = (p + r) + (q + s)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (x, w), grad),
            torch.autograd.grad(expected, (x, w), grad),
        )
        a.align_o_proj = False
        torch.testing.assert_close(a._project_output(x), a.o_proj(x))
