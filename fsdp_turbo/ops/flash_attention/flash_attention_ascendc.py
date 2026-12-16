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

"""Forward the complete native contract to TorchNPU without model policy."""

import torch
import torch_npu

from fsdp_turbo.ops.registry import register_op


@register_op("flash_attention", "ascendc", devices=("npu",))
def flash_attention_ascendc(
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
    """Return all seven native outputs and preserve native autograd."""
    return torch_npu.npu_fusion_attention(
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


_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


@register_op("causal_flash_attention", "ascendc", devices=("npu",))
def causal_flash_attention_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Preserve the native BNSD call and cached bottom-right causal mask."""
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    mask = None
    if is_causal:
        if query.device not in _CAUSAL_MASK_CACHE:
            _CAUSAL_MASK_CACHE[query.device] = torch.ones(2048, 2048, device=query.device).triu(1).bool()
        mask = _CAUSAL_MASK_CACHE[query.device]
    return flash_attention_ascendc(
        query,
        key,
        value,
        query.shape[1],
        "BNSD",
        scale=scaling,
        keep_prob=1.0 - dropout,
        atten_mask=mask,
        sparse_mode=3 if is_causal else 0,
    )[0]
