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

"""CPU regression test for GLM53 expert initialization after MXFP8 conversion."""

import pytest
import torch
from transformers import GlmMoeDsaConfig

pytest.importorskip("torchao_ascend")
mxfp8 = pytest.importorskip("torchao.mxfp8")

from fsdp_turbo.fsdp_turbo_config import QuantizeConfig  # noqa: E402
from fsdp_turbo.models.glm.glm53 import Glm53ForCausalLM  # noqa: E402
from fsdp_turbo.quantization import PreQuantWeight, apply_quantization_plan  # noqa: E402


def _expert_master_weights(model: Glm53ForCausalLM, quant_mode: str | None):
    for layer in model.model.layers:
        experts = layer.mlp.experts
        if quant_mode is not None:
            assert isinstance(experts._quant_config, mxfp8.MXFP8GMMConfig)
            assert experts._quant_config.quant_mode == quant_mode
        for weight in (experts.gate_up_proj, experts.down_proj):
            assert isinstance(weight, PreQuantWeight) == (quant_mode == "lp_ag")
            if isinstance(weight, PreQuantWeight):
                assert weight.config.enable_fsdp_low_precision_all_gather
                yield weight._tensor
            else:
                yield weight


@torch.no_grad()
def _initialize_model(quant_mode: str | None = None):
    torch.default_generator.manual_seed(5678)
    config = GlmMoeDsaConfig(
        num_hidden_layers=2,
        mlp_layer_types=["sparse", "sparse"],
        indexer_types=["full", "shared"],
        vocab_size=256,
        pad_token_id=None,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        index_head_dim=16,
        index_n_heads=4,
        index_topk=8,
        max_position_embeddings=128,
    )
    with torch.device("meta"):
        model = Glm53ForCausalLM(config)

    if quant_mode is not None:
        # A single expert shard would silently fall back to JIT quantization.
        efsdp_size = 2 if quant_mode == "lp_ag" else 1
        plan = QuantizeConfig(
            quant_recipe="mxfp8",
            quant_format="E4M3",
            converters=["quantize.moe.mx"],
            quant_apply_modules=["model.layers.{*}"],
            quant_gmm=True,
            enable_fsdp_low_precision_all_gather=quant_mode == "lp_ag",
            fsdp_world_size=efsdp_size,
        )
        apply_quantization_plan(model, plan, efsdp_size=efsdp_size)

    model.to_empty(device="cpu")
    # Poison empty storage so skipped initialization cannot pass by chance.
    for weight in _expert_master_weights(model, quant_mode):
        weight.fill_(float("nan"))
    for module in model.modules():
        module._is_hf_initialized = False
    model.init_weights()

    for weight in _expert_master_weights(model, quant_mode):
        assert torch.isfinite(weight).all()
        assert weight.std() > 0
    parameters = {
        name: parameter._tensor if isinstance(parameter, PreQuantWeight) else parameter
        for name, parameter in model.named_parameters()
    }
    return parameters, torch.get_rng_state()


@pytest.mark.parametrize("quant_mode", ["jit_quant", "lp_ag"])
def test_glm53_mxfp8_expert_initialization_matches_native(quant_mode: str):
    """Expert conversion must preserve all initial parameter bits and CPU RNG state."""
    with torch.random.fork_rng(devices=[]):
        native, native_rng = _initialize_model()
        converted, converted_rng = _initialize_model(quant_mode)

    assert native.keys() == converted.keys()
    for name, expected in native.items():
        actual = converted[name]
        assert expected.shape == actual.shape and expected.dtype == actual.dtype, name
        assert torch.equal(expected.contiguous().view(torch.uint8), actual.contiguous().view(torch.uint8)), name
    assert torch.equal(native_rng, converted_rng)
