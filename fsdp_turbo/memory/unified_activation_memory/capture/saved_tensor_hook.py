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

from __future__ import annotations

import weakref
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Callable

import torch
from torch.distributed.fsdp import FSDPModule
from torch.utils._pytree import tree_flatten
from torch.utils.hooks import RemovableHandle

from .checkpoint_hook import RecomputedOutput
from .hook import UnifiedActivationHook
from ..activation.offload.layer_dedup import LayerDedupKey
from ..utils.classifier import is_plain_tensor, resolve_base_tensor

if TYPE_CHECKING:
    from .checkpoint_hook import CheckpointOutputs
    from ..activation.base import ActivationBlueprint, UnifiedActivation


class UnifiedActivationSavedTensorHook(UnifiedActivationHook):
    """Route saved tensors to producer output reconstruction or ordinary Host capture."""

    def __init__(self) -> None:
        """Create a saved-tensor hook."""
        super().__init__()
        self._session: AbstractContextManager[None] | None = None
        self._output_scopes: list[weakref.WeakKeyDictionary[torch.UntypedStorage, list[RecomputedOutput]]] = []
        self._live_checkpoint_outputs: weakref.WeakSet[CheckpointOutputs] = weakref.WeakSet()
        self._scope_hooks: dict[torch.nn.Module, tuple[RemovableHandle, RemovableHandle]] = {}

    def register_model(self, model: torch.nn.Module) -> None:
        """Limit producer references to a single invocation of the owning FSDP unit."""
        needs_outputs = self.plan.resolver.needs_output_capture()
        if needs_outputs:
            for module in model.modules():
                if module in self._scope_hooks or (module is not model and not isinstance(module, FSDPModule)):
                    continue
                self._scope_hooks[module] = (
                    module.register_forward_pre_hook(self._enter_scope, prepend=True),
                    module.register_forward_hook(self._exit_scope, always_call=True),
                )
        if self._session is not None or not (needs_outputs or self.plan.resolver.needs_activation_hooks()):
            return
        session = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        session.__enter__()  # pylint: disable=unnecessary-dunder-call
        self._session = session

    def close(self) -> None:
        """Deactivate saved-tensor hooks."""
        if self._session is not None:
            self._session.__exit__(None, None, None)  # pylint: disable=unnecessary-dunder-call
            self._session = None
        for handles in self._scope_hooks.values():
            for handle in handles:
                handle.remove()
        self._scope_hooks.clear()
        self._output_scopes.clear()
        for outputs in tuple(self._live_checkpoint_outputs):
            outputs.close()
        self._live_checkpoint_outputs.clear()

    def _enter_scope(self, module: torch.nn.Module, args: tuple[object, ...]) -> None:
        self._output_scopes.append(weakref.WeakKeyDictionary())

    def _exit_scope(self, module: torch.nn.Module, args: tuple[object, ...], output: object) -> None:
        self._output_scopes.pop()

    def register_checkpoint_outputs(self, output: object, outputs: CheckpointOutputs) -> None:
        """Index eligible producer outputs for downstream saved-tensor capture."""
        if not self._output_scopes:
            return
        self._live_checkpoint_outputs.add(outputs)
        tensors = [leaf for leaf in tree_flatten(output)[0] if is_plain_tensor(leaf)]
        for index, tensor in enumerate(tensors):
            if tensor.layout != torch.strided or not tensor.numel() or tensor.is_conj() or tensor.is_neg():
                continue
            if not self.plan.is_model_state(tensor):
                entries = self._output_scopes[-1].setdefault(tensor.untyped_storage(), [])
                entries.append(RecomputedOutput(tensor, outputs, index))

    def _pack(self, tensor: torch.Tensor) -> PackedTensor | RecomputedOutput | torch.Tensor:
        """Translate one saved tensor into a plan-owned activation slot."""
        if not isinstance(tensor, torch.Tensor):
            return tensor
        output = self._find_checkpoint_output(tensor) if self._output_scopes else None
        if output is not None:
            return output
        slot = self.plan.capture_saved_tensor(tensor)
        if slot is None:
            # Keep the storage without retaining the original autograd node.
            return tensor.detach()
        activation, index = slot
        return PackedTensor(activation, index, self.plan.lifecycle.note_ref_dropped)

    def _unpack(self, packed: PackedTensor | RecomputedOutput | torch.Tensor) -> torch.Tensor:
        """Restore one autograd saved tensor through its activation."""
        if isinstance(packed, RecomputedOutput):
            return packed.unpack()
        if not isinstance(packed, PackedTensor):
            return packed
        return self.plan.restore_saved_tensor(packed.activation, packed.index)

    def _find_checkpoint_output(self, tensor: torch.Tensor) -> RecomputedOutput | None:
        """Match live storage only inside the current model or FSDP invocation."""
        index = self._output_scopes[-1]
        if not index or not is_plain_tensor(tensor) or tensor.layout != torch.strided or not tensor.numel():
            return None
        for producer in reversed(index.get(tensor.untyped_storage(), ())):
            if (token := producer.for_tensor(tensor)) is not None:
                return token
        return None

    def checkpoint_inputs(
        self, module_path: str, host_blueprint: ActivationBlueprint | None
    ) -> AbstractContextManager[None]:
        """Store each root independently so restoring it cannot trigger upstream replay."""

        def pack(tensor: torch.Tensor) -> SavedTensorValue:
            slot = self.plan.capture_checkpoint_dependency(tensor, module_path, host_blueprint)
            value = tensor.detach() if slot is None else PackedTensor(*slot, self.plan.lifecycle.note_ref_dropped)
            return SavedTensorValue(tensor, value, module_path, self._unpack)

        return torch.autograd.graph.saved_tensors_hooks(pack, SavedTensorValue.unpack)

    def capture_skipregion_tensors(self, module_path: str) -> AbstractContextManager[None]:
        """Route a saved skipregion's own backward tensors around the parent checkpoint hook."""

        def pack(tensor: torch.Tensor) -> SavedTensorValue | RecomputedOutput:
            value = self._pack(tensor)
            if isinstance(value, RecomputedOutput):
                return value
            return SavedTensorValue(tensor, value, module_path, self._unpack)

        return torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.unpack())

    def save_skipregion_outputs(
        self, tensors: list[torch.Tensor], module_path: str, blueprint: ActivationBlueprint
    ) -> list[SavedTensorValue]:
        """Save skipregion outputs for parent replay, keeping each shared storage atomic."""
        groups: dict[LayerDedupKey | int, list[int]] = {}
        for index, tensor in enumerate(tensors):
            key = LayerDedupKey.from_tensor(tensor) if is_plain_tensor(tensor) else id(tensor)
            groups.setdefault(key, []).append(index)
        saved: dict[int, SavedTensorValue] = {}
        for indices in groups.values():
            activation = self.plan.capture_checkpoint_views(
                [tensors[index] for index in indices], module_path, blueprint
            )
            for slot, index in enumerate(indices):
                source = tensors[index]
                value = source.detach()
                if activation is not None:
                    value = PackedTensor(activation, slot, self.plan.lifecycle.note_ref_dropped)
                saved[index] = SavedTensorValue(source, value, module_path, self._unpack)
        return [saved[index] for index in range(len(tensors))]


class SavedTensorValue:
    """One graph-owned saved value with version metadata and no strong source alias."""

    def __init__(
        self,
        source: torch.Tensor,
        value: torch.Tensor | PackedTensor,
        module_path: str,
        unpack: Callable[[torch.Tensor | PackedTensor], torch.Tensor],
    ) -> None:
        """Own a resident alias or Host token, preserving the original version and grad flag."""
        self._value = value
        self._module_path = module_path
        self.requires_grad = source.requires_grad
        self._unpack = unpack
        self._original_version = source._version
        self._source_versions: list[tuple[weakref.ReferenceType[torch.Tensor], int]] = []
        if not isinstance(value, torch.Tensor):
            # Weak references must not keep the offloaded device storage alive.
            for tensor in (source, resolve_base_tensor(source)):
                self._source_versions.append((weakref.ref(tensor), tensor._version))

    def unpack(self) -> torch.Tensor:
        """Validate and restore this value through its existing activation owner."""
        self.check_version()
        return self._unpack(self._value)

    def check_version(self) -> None:
        """Reject mutation instead of changing the parent's checkpoint save sequence."""
        if isinstance(self._value, torch.Tensor):
            changed = self._value._version != self._original_version
        else:
            changed = False
            for reference, version in self._source_versions:
                tensor = reference()
                if tensor is not None and tensor._version != version:
                    changed = True
                    break
        if changed:
            raise RuntimeError(f"saved tensor for {self._module_path!r} was modified in-place before backward")


class PackedTensor:
    """Lightweight object stored by autograd in place of a saved tensor."""

    __slots__ = ("_activation_ref", "index", "_finalizer", "__weakref__")

    def __init__(
        self,
        activation: UnifiedActivation,
        index: int,
        on_ref_dropped: "Callable[[UnifiedActivation], None] | None" = None,
    ) -> None:
        """Create the autograd token for one activation tensor."""
        self._activation_ref = weakref.ref(activation)
        self.index = index
        activation.add_ref()
        self._finalizer = weakref.finalize(
            self,
            _release_packed,
            self._activation_ref,
            on_ref_dropped,
        )

    @property
    def activation(self) -> UnifiedActivation:
        """Return the owner activation, failing if it was released early."""
        activation = self._activation_ref()
        if activation is None:
            raise RuntimeError("activation released before its saved tensor was unpacked")
        return activation


def _release_packed(
    activation_ref: "weakref.ReferenceType[UnifiedActivation]",
    on_ref_dropped: "Callable[[UnifiedActivation], None] | None",
) -> None:
    """Drop one saved-token reference and notify the activation owner."""
    activation = activation_ref()
    if activation is None:
        return
    activation.drop_ref()
    if on_ref_dropped is not None:
        on_ref_dropped(activation)
