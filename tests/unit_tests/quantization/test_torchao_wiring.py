# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""FSDPTurbo quantization wiring tests: import only library config classes
and verify conversion through the framework entry point. Internal compute
functions, operator arguments, and numerics are covered by torchao-ascend tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

pytest.importorskip("torchao_ascend")
pytest.importorskip("torchao.mxfp8")

from torchao_ascend.features.training.mxfp8 import MXFP8GMMConfig  # noqa: E402
from torchao.mxfp8_qat import MXFP8GMMQATConfig, MXFP8LinearQAT  # noqa: E402
from torchao.w4a8 import W4A8QATConfig, is_w4a8_qat_active  # noqa: E402

from fsdp_turbo.fsdp_turbo import FSDPTurbo  # noqa: E402
from fsdp_turbo.fsdp_turbo_config import EPPlanConfig, QuantizeConfig  # noqa: E402
from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules  # noqa: E402
from fsdp_turbo.quantization import PreQuantWeight, apply_quantization_plan  # noqa: E402


class _FusedExperts(nn.Module):
    """Minimal fused-layout MoE experts module (PatchKimiMoeExperts shape contract).

    Contraction dims (shape[1]) are block_size-aligned, as the real K3
    weights are (3584/3072 for block 32).
    """

    def __init__(self, num_experts=2, hidden=32, intermediate=32):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.act_fn = torch.nn.functional.silu
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden, 2 * intermediate))
        self.down_proj = nn.Parameter(torch.randn(num_experts, intermediate, hidden))


def _quantize_config(**overrides):
    fields = dict(
        quant_recipe="w4a8",
        block_size=32,
        quant_apply_modules=["layers.{*}.mlp.experts"],
        quant_ignored_modules=[],
        converters=["quantize.moe.w4a8"],
        extra_args={"quantize_weights": True},
    )
    fields.update(overrides)
    return QuantizeConfig(**fields)


class _Holder(nn.Module):
    """Wraps the experts module at the fqn the YAML patterns point at."""

    def __init__(self, experts):
        super().__init__()
        self.layers = nn.ModuleDict({"0": nn.ModuleDict({"mlp": nn.ModuleDict({"experts": experts})})})


def test_w4a8_prepare_fails_loudly_when_nothing_matched():
    plan = _quantize_config()
    model = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
    with pytest.raises(RuntimeError, match="patched 0 modules"):
        apply_quantization_plan(model, plan)


def test_w4a8_prepare_patches_matching_module_in_place():
    experts = _FusedExperts()
    model = _Holder(experts)
    orig_forward = experts.forward
    apply_quantization_plan(model, _quantize_config())
    assert bool(getattr(experts, "_w4a8_qat_active", False))
    assert experts._w4a8_block_size == 32
    assert experts.forward is not orig_forward


@pytest.mark.parametrize("communication_format", ["mxfp4", "mxfp8"])
def test_w4a8_prepare_wraps_before_ep_with_expert_shard_size(communication_format: str) -> None:
    """Four experts can be split over EP=2 and E-FSDP=2 even with dense FSDP=8."""
    experts = _FusedExperts(num_experts=4)
    model = _Holder(experts)
    model.other_experts = _FusedExperts(num_experts=4)
    plan = _quantize_config(w4a8_lp_ag_format=communication_format, fsdp_world_size=8)
    ep_plan = EPPlanConfig(apply_modules=["layers.{*}.mlp.experts"], apply_efsdp_modules=["layers.{0-1}.mlp.experts"])
    turbo = SimpleNamespace(
        model=model,
        config=SimpleNamespace(
            quantization=SimpleNamespace(quantization_plan=plan),
            distributed=SimpleNamespace(
                expert_parallel_size=2, expert_fully_shard_parallel_size=2, ep_plan=ep_plan, fsdp_plan=Mock()
            ),
        ),
        parallel_state=Mock(expert_fully_shard_parallel_size=2),
    )
    turbo.parallel_state.get_ep_device_mesh.return_value = Mock(device_type="cpu")
    FSDPTurbo.apply_quantization_modules(turbo)
    assert isinstance(experts.gate_up_proj, PreQuantWeight)
    assert isinstance(experts.down_proj, PreQuantWeight)
    assert not isinstance(model.other_experts.down_proj, PreQuantWeight)
    assert experts._quant_config.w4a8_lp_ag_format == communication_format
    assert experts._quant_config.fsdp_world_size == 2

    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("fsdp_turbo.distributed.expert_parallel.expert_parallel.distribute_experts_module"),
        patch("fsdp_turbo.fsdp_turbo.expert_fully_shard_modules", return_value=model) as shard,
    ):
        FSDPTurbo.apply_ep_modules(turbo)
    assert experts._quant_config.fsdp_world_size == 2
    assert plan.fsdp_world_size == 8
    assert shard.call_args.kwargs["enable_lp_all_gather"]


@pytest.mark.parametrize(
    "ep_target, efsdp_target, count, error",
    [
        ("other", "*", 4, "requires EP for layers.0.mlp.experts"),
        ("*", "other", 4, "requires E-FSDP for layers.0.mlp.experts"),
        ("*", "*", 6, "6 experts, which must be divisible"),
    ],
)
def test_w4a8_invalid_expert_plan_fails_before_prepare(
    ep_target: str, efsdp_target: str, count: int, error: str
) -> None:
    """A dense FSDP degree of two cannot validate the expert sharding plan."""
    experts = _FusedExperts(num_experts=count)
    plan = _quantize_config(w4a8_lp_ag_format="mxfp4", fsdp_world_size=2)
    ep_plan = EPPlanConfig(apply_modules=[ep_target], apply_efsdp_modules=[efsdp_target])
    with pytest.raises(ValueError, match=error):
        apply_quantization_plan(_Holder(experts), plan, ep_plan=ep_plan, ep_size=2, efsdp_size=2)
    assert not is_w4a8_qat_active(experts)


@pytest.mark.parametrize("shape", [(2, 32, 32), (4, 32, 33)])
def test_w4a8_invalid_down_projection_rejected_before_wrap(shape: tuple[int, int, int]) -> None:
    """Validate both projections before changing the first parameter."""
    experts = _FusedExperts(num_experts=4)
    experts.down_proj = nn.Parameter(torch.randn(shape))
    plan = _quantize_config(w4a8_lp_ag_format="mxfp4")
    ep_plan = EPPlanConfig(apply_modules=["*"], apply_efsdp_modules=["*"])
    with pytest.raises(ValueError, match="down_proj"):
        apply_quantization_plan(_Holder(experts), plan, ep_plan=ep_plan, ep_size=2, efsdp_size=2)
    assert not is_w4a8_qat_active(experts)


@pytest.mark.parametrize("enabled, communication_format", [(False, "mxfp4"), (True, None)])
def test_w4a8_online_quantization_keeps_master_weights(enabled: bool, communication_format: str | None) -> None:
    """Online quantization needs neither expert mesh metadata nor communication wrappers."""
    experts = _FusedExperts()
    weights = experts.gate_up_proj, experts.down_proj
    plan = _quantize_config(w4a8_lp_ag_format=communication_format, enable_fsdp_low_precision_all_gather=enabled)
    apply_quantization_plan(_Holder(experts), plan)
    assert is_w4a8_qat_active(experts)
    assert experts.gate_up_proj is weights[0] and experts.down_proj is weights[1]


def test_w4a8_ep_overlay_wiring():
    experts = _FusedExperts()
    model = _Holder(experts)
    apply_quantization_plan(model, _quantize_config())
    assert callable(experts.experts_forward)
    assert experts._quant_config.step == "prepare"
    config = experts._quant_config
    assert isinstance(config, W4A8QATConfig)
    assert config.dispatch_preprocess_fn is None
    compute = experts.experts_forward
    options = dict(
        enable_lp_all_gather=True,
        fsdp_world_size=2,
        fsdp_low_precision_all_gather_mode="persistent",
        weight_quant_fn=Mock(),
    )
    # Injecting callback metadata after prepare must not rewrap the weights.
    compatible_config = W4A8QATConfig(**options)
    assert compatible_config.enable_lp_all_gather
    mesh = Mock(device_type="cpu")
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("fsdp_turbo.distributed.expert_parallel.expert_parallel.distribute_experts_module"),
    ):
        expert_parallelize_modules(
            model,
            mesh,
            EPPlanConfig(apply_modules=["layers.0.mlp.experts"]),
            quantization_options=options,
        )
    assert experts.experts_forward == compute
    assert experts.forward != compute
    assert not isinstance(experts.gate_up_proj, PreQuantWeight)
    for name, value in options.items():
        assert getattr(config, name) == value
    for name in ("dispatch_preprocess_fn", "alltoall_dispatch_fn", "alltoall_combine_fn", "fixed_router_fn"):
        assert callable(getattr(config, name))


def test_unknown_converter_rejected():
    plan = _quantize_config(converters=["quantize.moe.nope"])
    with pytest.raises(ValueError, match="Unknown quantization converter"):
        apply_quantization_plan(nn.Sequential(nn.Linear(32, 32)), plan)


def test_quantize_installs_w8a16_expert_compute():
    """W8A16 QAT installs full and compute-only forwards without replacing master weights."""
    experts = _FusedExperts()
    # Current W8A16 kernels use out-first weights.
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.transpose(1, 2).contiguous())
    experts.down_proj = nn.Parameter(experts.down_proj.transpose(1, 2).contiguous())
    gate_up, down = experts.gate_up_proj, experts.down_proj
    apply_quantization_plan(
        _Holder(experts),
        _quantize_config(
            converters=["quantize.moe.w8a16"],
            quant_apply_modules=["layers.*"],
        ),
    )
    assert isinstance(experts._quant_config, MXFP8GMMQATConfig)
    assert experts._quant_config.weight_only is True
    assert experts._quant_config.block_size == 32
    assert callable(experts.experts_forward)
    assert experts.experts_forward.__self__ is experts
    assert experts.forward.__self__ is experts
    assert experts.experts_forward != experts.forward
    assert experts.gate_up_proj is gate_up
    assert experts.down_proj is down


def test_quantize_prepares_w8a16_linear():
    """Dense W8A16 converter class-swaps ``nn.Linear`` into ``MXFP8LinearQAT``."""
    linear = nn.Linear(32, 32)
    holder = nn.Module()
    holder.layers = nn.ModuleDict({"0": nn.ModuleDict({"mlp": nn.ModuleDict({"linear": linear})})})
    apply_quantization_plan(
        holder,
        _quantize_config(
            converters=["quantize.linear.w8a16"],
            quant_apply_modules=["layers.{*}"],
        ),
    )
    assert isinstance(linear, MXFP8LinearQAT)
    assert linear.config.weight_only is True
    assert linear.config.block_size == 32
    output = linear(torch.randn(4, 32))
    assert output.shape == (4, 32)


def test_quantize_installs_mx_expert_compute():
    """MXFP8 JIT conversion installs compute-only forward and preserves the module's master weights."""
    experts = _FusedExperts()
    gate_up, down = experts.gate_up_proj, experts.down_proj
    plan = _quantize_config(
        converters=["quantize.moe.mx"],
        quant_apply_modules=["layers.*"],
        enable_fsdp_low_precision_all_gather=False,
    )
    apply_quantization_plan(_Holder(experts), plan)
    assert isinstance(experts._quant_config, MXFP8GMMConfig)
    assert experts._quant_config.quant_mode == "jit_quant"
    assert callable(experts.experts_forward)
    assert experts.experts_forward.__self__ is experts
    assert experts.forward.__self__ is experts
    assert experts.experts_forward != experts.forward
    assert experts.gate_up_proj is gate_up
    assert experts.down_proj is down
