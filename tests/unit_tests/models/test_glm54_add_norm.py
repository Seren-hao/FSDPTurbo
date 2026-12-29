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

"""Tests for GLM54 fused residual propagation and the two-output VJP."""

import unittest

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig

from fsdp_turbo.models.glm.glm54.modeling_glm54 import Glm54FusedRMSNorm, Glm54TextModel


class TestGlm54AddNorm(unittest.TestCase):
    """Check rounding, gradients and loop boundaries."""

    def test_dual_output(self):
        torch.manual_seed(42)
        norm = Glm54FusedRMSNorm(128, eps=1e-5).bfloat16()
        update, residual = (torch.randn(2, 7, 128, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
        actual = norm((update, residual), return_residual=True)
        summed = update.float() + residual.float()
        ref = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + norm.variance_epsilon)
        expected = (ref * norm.weight).bfloat16(), summed.bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        targets = update, residual, norm.weight
        for branches in ((0,), (1,), (0, 1)):
            grad = [torch.randn_like(actual[j]) for j in branches]

            def backward(pair):
                return torch.autograd.grad(
                    [pair[j] for j in branches], targets, grad, retain_graph=True, allow_unused=True
                )

            torch.testing.assert_close(backward(actual), backward(expected))

    def test_regions(self):
        torch.manual_seed(11)
        config = GlmLoopTextConfig(
            vocab_size=128, pad_token_id=0, hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=2,
            loop_prelude_layers=2, loop_layers=2, loop_coda_layers=2, loop_cycles=2,
            first_k_dense_replace=6, mlp_layer_types=["dense"] * 6,
            q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=16, v_head_dim=16,
            index_topk=8, index_head_dim=128, index_n_heads=2, use_cache=False,
        )
        config._attn_implementation = "eager"
        config.indexer_loss_coeff = 0.0
        model = Glm54TextModel(config)
        observed = []

        def record(module, args):
            observed.append(isinstance(args[0], tuple))

        hooks = [layer.input_layernorm.register_forward_pre_hook(record) for layer in model.layers]
        x = torch.randn(1, 8, 64, requires_grad=True)
        result = model(inputs_embeds=x).last_hidden_state
        self.assertEqual(observed, [False, True] * 4)
        for hook in hooks:
            hook.remove()
        grad = torch.randn_like(result)
        targets = (x, model.layers[2].input_layernorm.weight, model.layers[2].post_attention_layernorm.weight)
        baseline = torch.autograd.grad(result, targets, grad)
        self.assertTrue(all(g.isfinite().all() and g.norm() > 0 for g in baseline))
        replay = checkpoint(lambda t: model(inputs_embeds=t).last_hidden_state, x, use_reentrant=False)
        torch.testing.assert_close(replay, result)
        torch.testing.assert_close(torch.autograd.grad(replay, targets, grad), baseline)
        for layer in model.layers:
            layer.use_fused_add_norm = False
        expanded = model(inputs_embeds=x).last_hidden_state
        torch.testing.assert_close(expanded, result, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(torch.autograd.grad(expanded, targets, grad), baseline, atol=2e-5, rtol=2e-5)


    @unittest.skipUnless(
        torch.accelerator.is_available() and torch.accelerator.current_accelerator().type == "npu",
        "Requires an Ascend device",
    )
    def test_fused_backward(self):
        """Exercise partial groups, strided upstream gradients and both output branches."""
        torch.manual_seed(42)
        device = torch.accelerator.current_accelerator()
        norm = Glm54FusedRMSNorm(6144, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.normal_()
        for rows in (1, 193):
            x, residual = (
                torch.randn(1, rows, 6144, device=device, dtype=torch.bfloat16, requires_grad=True)
                for _ in range(2)
            )
            targets = (x, residual, norm.weight)
            for indices in ((0,), (1,), (0, 1)):
                with self.subTest(rows=rows, outputs=indices):
                    actual = norm((x, residual), return_residual=True)
                    total = x.float() + residual.float()
                    unit = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + norm.variance_epsilon)
                    expected = ((unit * norm.weight.float()).to(x.dtype), total.to(x.dtype))
                    grads = [torch.randn_like(x[:, :1]).expand_as(x) for _ in indices]

                    def vjp(outputs):
                        return torch.autograd.grad([outputs[i] for i in indices], targets, grads, allow_unused=True)

                    got, ref = vjp(actual), vjp(expected)
                    self.assertTrue(torch.equal(got[0], got[1]))
                    for a, b in zip(got, ref):
                        if b is None:
                            self.assertIsNone(a)
                        else:
                            error = (a.float() - b.float()).norm() / b.float().norm()
                            self.assertLess(error.item(), 1e-3)
