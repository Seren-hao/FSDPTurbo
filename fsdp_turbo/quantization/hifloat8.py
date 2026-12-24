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

"""HiFloat8 training for Linear layers and packed experts."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING

import torch
from torch import nn

from fsdp_turbo.ops.grouped_matmul import grouped_matmul
from fsdp_turbo.ops.moe import permute, unpermute
from fsdp_turbo.utils.str_match import module_name_match

if TYPE_CHECKING:
    from torchao.hifloat8 import HiFloat8GMMConfig

    from fsdp_turbo.fsdp_turbo_config import QuantizeConfig


class _GroupedGemm(nn.Module):
    """Stateless projection converted in place by torchao's HiFloat8 GMM handler."""

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, trans_b: bool = False
    ) -> torch.Tensor:
        """Adapt cumulative offsets to the group sizes expected by grouped_matmul."""
        counts = offsets.diff(prepend=offsets.new_zeros(1))
        return grouped_matmul(x, counts, weight, weights_layout="linear" if trans_b else "input_major")


def _resolve_gate_activation(experts: nn.Module) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Resolve the model's full gate/up activation before falling back to a unary gate."""
    for name in ("apply_expert_activation", "_apply_activation", "_apply_gate"):
        if callable(getattr(experts, name, None)):
            # A method bound to the original experts would keep unsharded weights alive after EP.
            owner = copy(experts)
            owner._parameters = {}
            return getattr(owner, name)

    if any(getattr(experts, key, None) is not None for key in ("limit", "alpha", "swiglu_limit", "swiglu_alpha")):
        raise ValueError("HiFloat8 experts with custom SwiGLU parameters must provide apply_expert_activation().")
    if not callable(getattr(experts, "act_fn", None)):
        raise ValueError("HiFloat8 experts require act_fn or a full gate/up activation.")
    return None


class HiFloat8Experts(nn.Module):
    """Run gated experts with packed [expert, output, input] weights."""

    def __init__(self, experts: nn.Module, gmm: nn.Module) -> None:
        """Keep the original parameters and use the same stateless GMM for both projections."""
        super().__init__()
        if set(experts.state_dict()) != {"gate_up_proj", "down_proj"} or experts.down_proj.ndim != 3:
            raise ValueError("HiFloat8 experts support only two packed projection weights without bias.")
        self.gate_up_proj = experts.gate_up_proj
        self.down_proj = experts.down_proj
        self.num_experts, hidden, intermediate = self.down_proj.shape
        if self.gate_up_proj.shape != (self.num_experts, 2 * intermediate, hidden):
            raise ValueError("HiFloat8 experts require gate_up_proj [E, 2I, H] and down_proj [E, H, I].")
        self._gate_activation = _resolve_gate_activation(experts)
        self.act_fn = getattr(experts, "act_fn", None)
        self.gmm = gmm
        self.train(experts.training)

    @property
    def _quant_config(self) -> HiFloat8GMMConfig:
        return self.gmm.config

    def apply_expert_activation(self, intermediate: torch.Tensor) -> torch.Tensor:
        """Preserve the model's gated activation in both local and EP execution."""
        if self._gate_activation is not None:
            return self._gate_activation(intermediate)
        gate, up = intermediate.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def experts_forward(
        self,
        hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        activation_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gate_up_weight: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        prepare_down_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Project tokens already grouped by local expert. The caller applies routing probabilities."""
        gate_up_weight = self.gate_up_proj if gate_up_weight is None else gate_up_weight
        down_weight = self.down_proj if down_weight is None else down_weight
        offsets = tokens_per_expert.cumsum(0, dtype=torch.int64)
        intermediate = self.gmm(hidden_states, gate_up_weight, offsets, trans_b=True)
        activated = (activation_fn or self.apply_expert_activation)(intermediate)
        if prepare_down_fn is not None:
            down_weight = prepare_down_fn(down_weight)
        return self.gmm(activated, down_weight, offsets, trans_b=True)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Group tokens locally and apply each routing probability after the down projection."""
        inputs = hidden_states.reshape(-1, hidden_states.shape[-1])
        indices = top_k_index.reshape(inputs.shape[0], top_k_index.shape[-1]).to(torch.int32)
        expert_ids = indices.flatten().long()
        counts = expert_ids.new_zeros(self.num_experts).scatter_add_(0, expert_ids, torch.ones_like(expert_ids))
        if inputs.numel():
            inputs, restore = permute(inputs, indices)
        else:
            restore = None
        output = self.experts_forward(inputs, counts)
        if restore is None:
            return output.reshape_as(hidden_states) * top_k_weights.sum().to(output.dtype)
        return unpermute(output, restore, probs=top_k_weights.reshape_as(indices)).reshape_as(hidden_states)


def apply_hifloat8_plan(model: nn.Module, plan: QuantizeConfig, converter: str) -> None:
    """Convert selected Linear layers or packed experts before FSDP sharding.

    Path patterns select a module or its subtree. Exclusions take precedence.
    Raise if the requested converter would leave all modules unchanged.
    """
    from torchao.hifloat8 import HiFloat8GMMConfig, HiFloat8LinearConfig, linear_filter_fn
    from torchao.quantization import quantize_

    def selected(path: str) -> bool:
        def matches(pattern: str) -> bool:
            return module_name_match(pattern, path) or module_name_match(pattern + ".*", path)

        return any(map(matches, plan.quant_apply_modules or ())) and not any(
            map(matches, plan.quant_ignored_modules or ())
        )

    if converter == "quantize.linear.hifloat8":
        config = HiFloat8LinearConfig.from_dict(plan.extra_args)
        paths = {name for name, module in model.named_modules() if linear_filter_fn(module, name) and selected(name)}
    else:
        config = HiFloat8GMMConfig.from_dict(plan.extra_args)
        experts = {
            name: HiFloat8Experts(module, _GroupedGemm())
            for name, module in model.named_modules()
            if name.split(".")[-1] == "experts"
            and isinstance(getattr(module, "gate_up_proj", None), nn.Parameter)
            and isinstance(getattr(module, "down_proj", None), nn.Parameter)
            and selected(name)
        }
        for name, module in experts.items():
            model.set_submodule(name, module)
        paths = {f"{name}.gmm" for name in experts}

    if not paths:
        raise RuntimeError(f"{converter} matched 0 modules; check quant_apply_modules, exclusions and module layout.")
    quantize_(model, config, filter_fn=lambda module, fqn: fqn in paths)
