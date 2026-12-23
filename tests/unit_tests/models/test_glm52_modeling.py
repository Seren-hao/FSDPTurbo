# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the GLM-5.2 (glm_moe_dsa) FSDPTurbo modeling adapter."""

import unittest

import torch
from transformers.masking_utils import create_causal_mask

from fsdp_turbo.models.glm.glm52 import (
    Glm52Attention,
    Glm52ForCausalLM,
    restore_glm52_fp32_modules,
)
from tests.unit_tests.models.glm52_test_utils import (
    build_config,
    build_inputs,
    force_cpu_ops,
)

# These tests run on CPU: force the operator registry to pick the torch
# implementations even when torch_npu is importable on the host.
force_cpu_ops()


class TestGlm52ForCausalLM(unittest.TestCase):
    def _train_forward_backward(self, **config_overrides):
        torch.manual_seed(42)
        model = Glm52ForCausalLM(build_config(**config_overrides))
        model.train()
        input_ids, attention_mask, labels = build_inputs()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()
        return model, outputs


class TestGlm52StockParity(unittest.TestCase):
    """The adapter with every knob off must reproduce stock transformers exactly."""

    def _build_stock_model(self):
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

        torch.manual_seed(7)
        stock = GlmMoeDsaForCausalLM(build_config())
        stock.eval()
        return stock

    def _build_ours(self, stock, **config_overrides):
        torch.manual_seed(7)
        ours = Glm52ForCausalLM(build_config(**config_overrides))
        ours.load_state_dict(stock.state_dict())
        ours.eval()
        return ours


class TestGlm52Helpers(unittest.TestCase):
    def test_restore_glm52_fp32_modules(self):
        model = Glm52ForCausalLM(build_config())
        for parameter in model.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
        for buffer in model.buffers():
            buffer.data = buffer.data.to(torch.bfloat16)
        restore_glm52_fp32_modules(model)
        for layer in model.model.layers:
            # The indexer projection follows the model dtype (bf16 training
            # keeps it bf16 — HF `_keep_in_fp32_modules` only applies to fp16).
            if layer.self_attn.indexer is not None:
                self.assertEqual(layer.self_attn.indexer.weights_proj.weight.dtype, torch.bfloat16)
            if hasattr(layer.mlp, "gate"):
                self.assertEqual(layer.mlp.gate.e_score_correction_bias.dtype, torch.float32)


class TestGlm52ContextParallelMasks(unittest.TestCase):
    """The CP mask builders must reproduce the full-sequence eager masks."""

    def _build_attention(self):
        torch.manual_seed(11)
        attention = Glm52Attention(build_config(), 0)
        attention.eval()
        return attention

    def test_cp_attention_mask_equals_full_sequence_mask(self):
        attention = self._build_attention()
        batch_size, sequence_length = 2, 16
        positions = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1)
        padding = torch.ones(batch_size, sequence_length, dtype=torch.long)
        padding[1, 12:] = 0
        topk_indices = (
            torch.stack([torch.randperm(sequence_length)[:6] for _ in range(batch_size * sequence_length)])
            .view(batch_size, sequence_length, 6)
            .to(torch.int32)
        )
        # Clamp selections to the causal past so both paths share valid inputs.
        causal_limit = positions.unsqueeze(-1).expand(-1, -1, 6)
        topk_indices = torch.minimum(topk_indices, causal_limit.to(torch.int32))

        full_mask = create_causal_mask(
            config=build_config(),
            inputs_embeds=torch.zeros(batch_size, sequence_length, 64),
            attention_mask=padding,
            past_key_values=None,
            position_ids=positions,
        )
        eager_mask = attention._topk_attention_mask(
            topk_indices,
            torch.float32,
            sequence_length,
            base_mask=full_mask,
            query_positions=positions,
        )
        cp_mask = attention._topk_attention_mask(
            topk_indices,
            torch.float32,
            sequence_length,
            query_positions=positions,
            padding=padding,
        )
        dtype_min = torch.finfo(torch.float32).min
        self.assertEqual(tuple(cp_mask.shape), (batch_size, 1, sequence_length, sequence_length))
        self.assertTrue(torch.equal(eager_mask == dtype_min, cp_mask == dtype_min))
        self.assertTrue(torch.equal(eager_mask == 0.0, cp_mask == 0.0))


class TestGlm52FsdpWrap(unittest.TestCase):
    """FSDP2 wrapping must not change greedy generation on a single-rank gloo mesh."""


if __name__ == "__main__":
    unittest.main()
