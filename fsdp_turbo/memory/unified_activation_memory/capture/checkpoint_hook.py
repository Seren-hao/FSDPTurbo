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
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial, wraps
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from .forward_hook import UnifiedActivationForwardHook
from .hook import UnifiedActivationHook
from .skipregion import CheckpointInvocation
from ..activation.offload.base import view_span
from ..utils.classifier import is_plain_tensor, resolve_base_tensor
from ..utils.data import TensorMeta

if TYPE_CHECKING:
    from .saved_tensor_hook import UnifiedActivationSavedTensorHook
    from ..plan.resolver import CheckpointBlueprint

RecomputeContextFactory = Callable[[nn.Module], AbstractContextManager[None]]


class UnifiedActivationCheckpointHook(UnifiedActivationHook):
    """Install native non-reentrant checkpoint on statically selected region roots."""

    def __init__(
        self,
        *,
        forward_hook: UnifiedActivationForwardHook,
        saved_tensor_hook: UnifiedActivationSavedTensorHook,
        recompute_context: RecomputeContextFactory | None = None,
    ) -> None:
        """Reuse UAM forward protection and input capture; PyTorch owns replay.

        ``recompute_context`` is called once per checkpoint at its original
        forward with the checkpointed module. The returned context must be
        re-entrant because every replay enters it again.

        Args:
            forward_hook: UAM forward protection shared with the plan.
            saved_tensor_hook: UAM boundary capture shared with the plan.
            recompute_context: Model replay context factory, or ``None``.
        """
        super().__init__()
        self._forward_hook = forward_hook
        self._saved_tensor_hook = saved_tensor_hook
        self._recompute_context = recompute_context
        self._forward_bindings: dict[nn.Module, _CheckpointBinding] = {}
        self._current_invocation: ContextVar[CheckpointInvocation | None] = ContextVar(
            "uam_checkpoint_invocation", default=None
        )
        self._live_invocations: weakref.WeakSet[CheckpointInvocation] = weakref.WeakSet()

    def register_model(self, model: nn.Module) -> None:
        """Install a model-root checkpoint when the policy selects the root."""
        self.add_module(model, "")

    def add_module(self, module: nn.Module, module_path: str) -> None:
        """Bind a selected module once; installation errors propagate directly."""
        if module in self._forward_bindings:
            return
        policy = self.plan.resolver.get_policy(module_path)
        original_forward = module.forward
        if policy.checkpoint is not None:
            installed_forward = self._wrap_checkpoint_forward(module, original_forward, module_path, policy.checkpoint)
        elif policy.skipregion == module_path:
            installed_forward = self._wrap_skipregion_forward(original_forward, module, module_path)
        else:
            return
        binding = _CheckpointBinding(
            module, module_path, original_forward, installed_forward, "forward" in module.__dict__
        )
        module.forward = installed_forward
        self._forward_bindings[module] = binding

    def close(self) -> None:
        """Restore every binding, retaining failed bindings for a later retry."""
        with ExitStack() as cleanup:
            for invocation in tuple(self._live_invocations):
                cleanup.callback(invocation.close)
            for module in self._forward_bindings:
                cleanup.callback(self._remove, module)

    def _wrap_checkpoint_forward(
        self,
        module: nn.Module,
        original_forward: Callable[..., object],
        module_path: str,
        blueprint: CheckpointBlueprint,
    ) -> Callable[..., object]:
        needs_host_hooks = self.plan.resolver.needs_activation_hooks()
        needs_module_guard = needs_host_hooks or blueprint.has_skipregions
        forward = (
            self._forward_hook.wrap_checkpoint_forward(original_forward) if needs_module_guard else original_forward
        )
        # Checkpoint roots retain their explicit input policy even when output capture is active.
        needs_input_capture = needs_host_hooks or self.plan.resolver.needs_output_capture()
        checkpoint_contexts = partial(self._checkpoint_contexts, module)

        @wraps(original_forward)
        def checkpoint_forward(*args: object, **kwargs: object) -> object:
            if not torch.is_grad_enabled():
                return original_forward(*args, **kwargs)
            function = forward
            outputs = CheckpointOutputs() if blueprint.with_output else None
            if outputs is not None:
                function = outputs.wrap_forward(function)
            function, inputs = _flatten_checkpoint_call(function, args, kwargs)
            early_stop_context = nullcontext() if blueprint.early_stop else set_checkpoint_early_stop(False)
            input_capture_context = (
                self._saved_tensor_hook.checkpoint_inputs(module_path, blueprint.input_host_blueprint)
                if needs_input_capture
                else nullcontext()
            )
            invocation = None
            if blueprint.has_skipregions:
                invocation = CheckpointInvocation(self._current_invocation, checkpoint_contexts)
                self._live_invocations.add(invocation)
            try:
                with early_stop_context, input_capture_context:
                    output = checkpoint(
                        function,
                        *inputs,
                        use_reentrant=False,
                        preserve_rng_state=True,
                        determinism_check="default",
                        context_fn=invocation.contexts if invocation is not None else checkpoint_contexts,
                    )
                if outputs is not None:
                    self._saved_tensor_hook.register_checkpoint_outputs(output, outputs)
                return output
            except BaseException:
                if outputs is not None:
                    outputs.close()
                if invocation is not None:
                    invocation.close()
                raise

        return checkpoint_forward

    def _wrap_skipregion_forward(
        self, original_forward: Callable[..., object], module: nn.Module, module_path: str
    ) -> Callable[..., object]:
        forward_with_capture = self._forward_hook.wrap_skipregion_forward(
            original_forward, module, module_path, self._saved_tensor_hook.capture_skipregion_tensors
        )
        blueprint = replace(
            self.plan.resolver.get_policy(module_path).activation_blueprint, is_checkpoint_dependency=True
        )

        save_boundary_outputs = partial(
            self._saved_tensor_hook.save_skipregion_outputs, module_path=module_path, blueprint=blueprint
        )

        @wraps(original_forward)
        def skipregion_forward(*args: object, **kwargs: object) -> object:
            invocation = self._current_invocation.get()
            if invocation is None:
                return original_forward(*args, **kwargs)
            return invocation.run_or_restore_skipregion(
                module_path, forward_with_capture, args, kwargs, save_boundary_outputs
            )

        return skipregion_forward

    def _checkpoint_contexts(
        self, module: nn.Module
    ) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
        """Capture the model replay context at the original forward, once per checkpoint."""
        if self._recompute_context is None:
            return nullcontext(), nullcontext()
        return nullcontext(), self._recompute_context(module)

    def _remove(self, module: nn.Module) -> None:
        binding = self._forward_bindings.get(module)
        if binding is not None:
            binding.restore()
            self._forward_bindings.pop(module)


class CheckpointOutputs:
    """Own one checkpoint call's boundary saves and restored-value cache."""

    def __init__(self) -> None:
        """Start without retaining any device outputs."""
        self._output_saver: torch.Tensor | None = None  # Empty Tensor keeping the output-save node alive.
        self._restored_outputs: tuple[torch.Tensor, ...] | None = None
        self._closed = False

    def wrap_forward(self, function: Callable[..., object]) -> Callable[..., object]:
        """Append boundary saves without retaining their owner in the replay closure."""
        # The checkpoint frame owns this closure; a strong owner reference would form a cycle.
        outputs_ref = weakref.ref(self)

        def forward_with_outputs(*inputs: object, **kwargs: object) -> object:
            output = function(*inputs, **kwargs)
            output_tensors = [leaf.detach() for leaf in tree_flatten(output)[0] if is_plain_tensor(leaf)]
            # Detached inputs keep this auxiliary node disconnected from the model's backward graph.
            output_saver = _SaveCheckpointOutputs.apply(torch.empty(0, requires_grad=True), *output_tensors)
            saved_outputs = outputs_ref()
            if saved_outputs is not None and saved_outputs._output_saver is None and not saved_outputs._closed:
                saved_outputs._output_saver = output_saver
            return output

        return forward_with_outputs

    def restore(self, index: int) -> torch.Tensor:
        """Trigger native replay once and reuse restored values for subsequent consumers."""
        if self._closed:
            raise RuntimeError("checkpoint outputs were released by manager.close()")
        if self._restored_outputs is None:
            self._restored_outputs = self._output_saver.grad_fn.saved_tensors
        return self._restored_outputs[index]

    def close(self) -> None:
        """Release graph-owned inputs and restored output storage."""
        self._output_saver = None
        self._restored_outputs = None
        self._closed = True


class RecomputedOutput:
    """A saved producer output or a view into it."""

    def __init__(
        self, source: torch.Tensor, outputs: CheckpointOutputs, index: int, *, producer: RecomputedOutput | None = None
    ) -> None:
        """Keep a reconstruction slot and weak mutation guards for the original value."""
        self._source_ref = weakref.ref(source)
        self._source_version = source._version
        base = resolve_base_tensor(source)
        self._base_ref = weakref.ref(base)
        self._base_version = base._version
        self._checkpoint_outputs = outputs
        self._output_index = index
        self._meta = TensorMeta.from_tensor(source)
        self._producer = producer
        self._dense = producer is None and (
            source.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense.default(source)
        )

    def for_tensor(self, tensor: torch.Tensor) -> RecomputedOutput | None:
        """Accept only views whose elements are covered by the producer."""
        source = self._meta
        if tensor.dtype != source.dtype or tensor.is_conj() or tensor.is_neg():
            return None
        if tensor._version != self._source_version:
            raise RuntimeError("checkpoint output was modified in-place before capture")
        if self._source_ref() is tensor:
            return self
        alias = RecomputedOutput(tensor, self._checkpoint_outputs, self._output_index, producer=self)
        view = alias._meta
        if (view.shape, view.stride, view.storage_offset) == (source.shape, source.stride, source.storage_offset):
            return alias
        # A strided output with holes must not capture an unrelated sibling slice.
        offset = view.storage_offset - source.storage_offset
        _, length = view_span(view)
        if not self._dense or offset < 0 or (offset + length) * tensor.element_size() > source.nbytes:
            return None
        return alias

    def unpack(self) -> torch.Tensor:
        """Reject mutation after capture and restore through the producer checkpoint."""
        for reference, version in ((self._source_ref, self._source_version), (self._base_ref, self._base_version)):
            tensor = reference()
            if tensor is not None and tensor._version != version:
                raise RuntimeError("checkpoint output was modified in-place before backward")
        if self._producer is None:
            return self._checkpoint_outputs.restore(self._output_index)
        output = self._producer.unpack()
        if output.stride() != self._producer._meta.stride:
            raise RuntimeError("checkpoint output stride changed during replay")
        offset = output.storage_offset() + self._meta.storage_offset - self._producer._meta.storage_offset
        return output.as_strided(self._meta.shape, self._meta.stride, offset)


@dataclass
class _CheckpointBinding:
    """Restore the original instance attribute without overwriting another owner."""

    module: nn.Module
    module_path: str
    original_forward: Callable[..., object]
    installed_forward: Callable[..., object]
    had_instance_forward: bool

    def restore(self) -> None:
        if self.module.__dict__.get("forward") is not self.installed_forward:
            raise RuntimeError(f"checkpoint forward binding for {self.module_path!r} was replaced externally")
        if self.had_instance_forward:
            self.module.forward = self.original_forward
        else:
            del self.module.forward


class _SaveCheckpointOutputs(torch.autograd.Function):
    """Expose boundary saves to checkpoint through an empty, separate autograd output."""

    @staticmethod
    def forward(ctx, placeholder, *outputs):
        ctx.save_for_backward(*outputs)
        return placeholder

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise RuntimeError("checkpoint output saver does not participate in model backward")


def _flatten_checkpoint_call(
    function: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> tuple[Callable[..., object], list[object]]:
    """Expose unique input leaves to checkpoint without retaining Tensor arguments.

    Rebuild supported pytree containers and preserve repeated leaf identities.
    Non-Tensor leaves remain references and must obey checkpoint's replay contract.
    """
    # Tensor subclasses may register a custom pytree representation, so require the exact type.
    if not kwargs and len(args) == 1 and type(args[0]) is torch.Tensor:  # pylint: disable=unidiomatic-typecheck
        return function, [args[0]]
    leaves, tree_spec = tree_flatten((args, kwargs))
    unique_inputs: list[object] = []
    input_indices: dict[int, int] = {}
    leaf_indices: list[int] = []
    for leaf in leaves:
        identity = id(leaf)
        if identity not in input_indices:
            input_indices[identity] = len(unique_inputs)
            unique_inputs.append(leaf)
        leaf_indices.append(input_indices[identity])

    # Capture only structure and indices; retaining input tensors here would defeat offload.
    def call_with_flat_inputs(*inputs: object) -> object:
        restored_leaves = [inputs[index] for index in leaf_indices]
        original_args, original_kwargs = tree_unflatten(restored_leaves, tree_spec)
        return function(*original_args, **original_kwargs)

    return call_with_flat_inputs, unique_inputs
