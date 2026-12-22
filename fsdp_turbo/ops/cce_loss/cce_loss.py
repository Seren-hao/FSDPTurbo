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

"""Backend-dispatched cross-entropy over vocabulary tiles."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import cce_loss_eager  # noqa: F401

try:
    from . import cce_loss_triton  # noqa: F401
except ImportError:
    pass


def cce_loss(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    vocab_tile_size: int = 4096,
    ignore_index: int = -100,
    store_logits: bool = False,
    enable_dynamic_weight_grad_tiling: bool = False,
) -> torch.Tensor:
    """Compute summed linear cross-entropy for flattened, already-shifted tokens.

    Args:
        hidden_states: Token features with shape ``[N, H]``.
        head_weight: Classifier weight with shape ``[V, H]``.
        shift_labels: Target token IDs with shape ``[N]``.
        vocab_tile_size: Vocabulary tile size used by fused backends.
        ignore_index: Target value excluded from the loss and gradients.
        store_logits: Save full logits in the hidden dtype for backward instead of
            recomputing vocabulary tiles. This trades ``N * V * element_size`` bytes
            of device memory for one fewer projection pass. No logits are saved when
            gradients are disabled or neither input requires gradients.
        enable_dynamic_weight_grad_tiling: Opt into in-place Triton scaling with at most
            8192 rows per 192 MiB target tile and FP32 hidden scaling before casting.
            False preserves the original full-matrix multiply. Ignored by eager.

    Returns:
        Scalar summed cross-entropy loss.
    """
    store_logits = (
        store_logits and torch.is_grad_enabled() and (hidden_states.requires_grad or head_weight.requires_grad)
    )
    return dispatch_op(
        "cce_loss",
        hidden_states,
        head_weight,
        shift_labels,
        vocab_tile_size=vocab_tile_size,
        ignore_index=ignore_index,
        store_logits=store_logits,
        enable_dynamic_weight_grad_tiling=enable_dynamic_weight_grad_tiling,
    )
