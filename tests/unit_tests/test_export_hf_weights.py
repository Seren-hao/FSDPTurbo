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

"""CPU unit tests for FSDPTurbo.export_hf_weights."""

from collections.abc import Iterable, Iterator

import pytest
import torch
from torch import nn

from fsdp_turbo.fsdp_turbo import FSDPTurbo


class _StubTurbo(FSDPTurbo):
    def __init__(self, model: nn.Module):
        super(FSDPTurbo, self).__init__()
        self.model = model


def _make_stub_turbo(model: nn.Module) -> FSDPTurbo:
    return _StubTurbo(model)


def test_export_hf_weights_passes_through_lazily_without_model_hook():
    consumed = []

    def _stream() -> Iterator[tuple[str, torch.Tensor]]:
        for idx in range(3):
            consumed.append(idx)
            yield f"layer.{idx}.weight", torch.tensor([float(idx)])

    turbo = _make_stub_turbo(nn.Linear(2, 2))
    exported = turbo.export_hf_weights(_stream())

    assert not consumed
    first_name, first_tensor = next(exported)
    assert first_name == "layer.0.weight"
    assert torch.equal(first_tensor, torch.tensor([0.0]))
    assert consumed == [0]

    remaining = list(exported)
    assert [name for name, _ in remaining] == ["layer.1.weight", "layer.2.weight"]
    assert consumed == [0, 1, 2]


def test_export_hf_weights_delegates_to_model_exporter():
    class _FusedExpertModel(nn.Module):
        def export_hf_weights(
            self,
            weights: Iterable[tuple[str, torch.Tensor]],
        ) -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if name.endswith(".gate_up_proj"):
                    prefix = name[: -len(".gate_up_proj")]
                    gate, up = tensor.chunk(2, dim=1)
                    yield f"{prefix}.gate_proj.weight", gate.contiguous()
                    yield f"{prefix}.up_proj.weight", up.contiguous()
                else:
                    yield name, tensor

    gate = torch.randn(2, 4, 8)
    up = torch.randn(2, 4, 8)
    norm = torch.randn(8)
    raw = [
        ("model.layers.0.moe.gate_up_proj", torch.cat((gate, up), dim=1)),
        ("model.norm.weight", norm),
    ]

    turbo = _make_stub_turbo(_FusedExpertModel())
    exported = dict(turbo.export_hf_weights(raw))

    assert set(exported) == {
        "model.layers.0.moe.gate_proj.weight",
        "model.layers.0.moe.up_proj.weight",
        "model.norm.weight",
    }
    assert torch.equal(exported["model.layers.0.moe.gate_proj.weight"], gate)
    assert torch.equal(exported["model.layers.0.moe.up_proj.weight"], up)
    assert torch.equal(exported["model.norm.weight"], norm)


def test_export_hf_weights_ignores_non_callable_attribute():
    model = nn.Linear(2, 2)
    model.export_hf_weights = "not-callable"  # type: ignore[attr-defined]
    turbo = _make_stub_turbo(model)

    items = [("weight", torch.ones(2, 2))]
    exported = list(turbo.export_hf_weights(items))
    assert len(exported) == 1
    assert exported[0][0] == "weight"
    assert torch.equal(exported[0][1], items[0][1])


def test_export_hf_weights_falls_back_to_fsdp_wrapped_module():
    class _InnerModel(nn.Module):
        def export_hf_weights(self, weights):
            for name, tensor in weights:
                yield f"hf.{name}", tensor

    class _FSDP1Wrapper(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self._fsdp_wrapped_module = inner

    turbo = _make_stub_turbo(_FSDP1Wrapper(_InnerModel()))
    exported = turbo.export_hf_weights([("w", torch.tensor([1.0]))])
    assert isinstance(exported, Iterator)
    name, tensor = next(exported)
    assert name == "hf.w"
    assert torch.equal(tensor, torch.tensor([1.0]))


@pytest.mark.parametrize(
    "eager_builder",
    [list, tuple, dict],
    ids=["list", "tuple", "dict"],
)
def test_export_hf_weights_rejects_non_iterator_hook(eager_builder):
    class _EagerModel(nn.Module):
        def export_hf_weights(self, weights):
            return eager_builder(weights)

    turbo = _make_stub_turbo(_EagerModel())
    with pytest.raises(TypeError, match="lazy Iterator/Generator"):
        turbo.export_hf_weights([("w", torch.tensor([1.0]))])
