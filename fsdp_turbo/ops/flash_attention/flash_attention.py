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

"""Native, Transformers callback, and causal attention interfaces."""

import logging

import torch

from fsdp_turbo.ops.registry import dispatch_op
from fsdp_turbo.utils.device import get_accelerator_name
from fsdp_turbo.utils.log import log_warning_once
from . import flash_attention_eager, transformers_flash_attention_eager  # noqa: F401

try:
    from . import flash_attention_ascendc  # noqa: F401
except ImportError:
    pass


try:
    from . import transformers_flash_attention_ascendc  # noqa: F401
except ImportError:
    pass


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    head_num: int,
    input_layout: str,
    pse: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    atten_mask: torch.Tensor | None = None,
    scale: float = 1.0,
    keep_prob: float = 1.0,
    pre_tockens: int = 2147483647,
    next_tockens: int = 2147483647,
    inner_precise: int = 0,
    prefix: list[int] | tuple[int, ...] | None = None,
    actual_seq_qlen: list[int] | tuple[int, ...] | None = None,
    actual_seq_kvlen: list[int] | tuple[int, ...] | None = None,
    sparse_mode: int = 0,
    gen_mask_parallel: bool = True,
    sync: bool = False,
    softmax_layout: str = "",
    sink: torch.Tensor | None = None,
    dropout_mask: torch.Tensor | None = None,
    seed: int = 0,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Compute attention with the ``npu_fusion_attention`` argument contract.

    Layouts are BSH, SBH, BNSD, BSND and packed TND. Boolean/uint8
    ``atten_mask`` entries equal to one exclude keys. TND endpoints are
    cumulative lengths without an initial zero. ``scale`` defaults to one.
    Returns output, float32 max/sum statistics, the reserved empty tensor,
    backend-specific seed, offset and dropout element count. Statistics use eight
    repeated lanes; TND defaults to segment-wise NTD storage.

    Eager internal dropout uses PyTorch's global RNG, requires default
    seed/offset arguments and returns zero placeholders for them. With an
    external packed mask, eager returns seed/offset as metadata only.
    See ``docs/zh/features/flash_attention.md`` for sparse modes, dropout
    replay, execution controls and native platform restrictions.
    """
    return dispatch_op(
        "flash_attention",
        query,
        key,
        value,
        head_num,
        input_layout,
        pse=pse,
        padding_mask=padding_mask,
        atten_mask=atten_mask,
        scale=scale,
        keep_prob=keep_prob,
        pre_tockens=pre_tockens,
        next_tockens=next_tockens,
        inner_precise=inner_precise,
        prefix=prefix,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen,
        sparse_mode=sparse_mode,
        gen_mask_parallel=gen_mask_parallel,
        sync=sync,
        softmax_layout=softmax_layout,
        sink=sink,
        dropout_mask=dropout_mask,
        seed=seed,
        offset=offset,
    )


def transformers_flash_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool = True,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """Compute attention via device-dispatched fused op or eager fallback.

    Args:
        module: The attention module (provides ``config``, ``layer_idx``).
        query/key/value: ``[B, H, S, D]`` tensors (BNSD layout).
        attention_mask: 4-D additive-float ``[B, 1, S, S]`` mask, or ``None``.
        scaling: Softmax scale (``head_dim ** -0.5``).
        dropout: Dropout probability.
        is_causal: Whether the original attention was causal.

    Returns:
        Tuple ``(attn_output, None)``.
    """
    return dispatch_op(
        "transformers_flash_attention",
        module,
        query,
        key,
        value,
        attention_mask,
        scaling=scaling,
        dropout=dropout,
        is_causal=is_causal,
        **kwargs,
    )


def causal_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Return BNSD attention with bottom-right causality for unequal Q/K lengths.

    Inputs have matching head counts and dimensions. ``dropout`` is applied
    independently of module training state. Backend selection uses Q's device.
    """
    return dispatch_op(
        "causal_flash_attention",
        query,
        key,
        value,
        scaling=scaling,
        dropout=dropout,
        is_causal=is_causal,
    )


logger = logging.getLogger(__name__)

_FLASH_ATTN_REGISTERED = False


def register_flash_attention() -> None:
    """Register :func:`transformers_flash_attention` as the ``flash_attention_2`` backend."""
    global _FLASH_ATTN_REGISTERED
    if _FLASH_ATTN_REGISTERED or get_accelerator_name() != "npu":
        return

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("flash_attention_2", transformers_flash_attention)

        _FLASH_ATTN_REGISTERED = True
    except (ImportError, AttributeError) as exc:
        log_warning_once(logger, f"flash_attention_2 backend not registered: {exc}")
