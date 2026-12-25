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

"""Backend-dispatched dual-bank (sliding-window + sparse top-k) absorbed MLA attention."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, import_optional_backend

import_module(".dual_bank_sparse_flash_mla_eager", __package__)
import_optional_backend("dual_bank_sparse_flash_mla", "ascendc")


def dual_bank_sparse_flash_mla(
    query: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    query_rope: torch.Tensor,
    ori_key_rope: torch.Tensor,
    cmp_key_rope: torch.Tensor,
    scale: float,
    *,
    cmp_ratio: int = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
) -> torch.Tensor:
    """Compute absorbed dual-bank MLA sparse attention for BSND or packed TND inputs.

    Args:
        query: Absorbed query tensor shaped ``[B, S, H, R]`` (BSND) or ``[T_q, H, R]`` (TND).
        ori_kv: Sliding-window KV latent bank shaped ``[B, S, 1, R]`` or ``[T_ori, 1, R]``.
        cmp_kv: Top-k selected KV latent bank shaped ``[B, S, 1, R]`` or ``[T_cmp, 1, R]``.
        cmp_sparse_indices: Selected indices into ``cmp_kv`` padded with ``-1``.
        query_rope: Query RoPE tensor.
        ori_key_rope: Key RoPE tensor for ``ori_kv``.
        cmp_key_rope: Key RoPE tensor for ``cmp_kv``.
        scale: Attention logit scale factor.
        cmp_ratio: Compression ratio of ``cmp_kv``.
        cu_seqlens_q: Cumulative query lengths ``[0, ..., T_q]`` for TND mode.
        cu_seqlens_ori_kv: Cumulative ``ori_kv`` lengths ``[0, ..., T_ori]`` for TND mode.
        cu_seqlens_cmp_kv: Cumulative ``cmp_kv`` lengths ``[0, ..., T_cmp]`` for TND mode.
        ori_win_left: Left sliding-window span on ``ori_kv``.
        ori_win_right: Right sliding-window span on ``ori_kv``.

    Returns:
        Attention output tensor with the same shape and dtype as ``query``.
    """
    cu_flags = (cu_seqlens_q is None, cu_seqlens_ori_kv is None, cu_seqlens_cmp_kv is None)
    if any(cu_flags) and not all(cu_flags):
        raise ValueError("cu_seqlens_q, cu_seqlens_ori_kv, and cu_seqlens_cmp_kv must all be set or all be None.")
    return dispatch_op(
        "dual_bank_sparse_flash_mla",
        query,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        query_rope,
        ori_key_rope,
        cmp_key_rope,
        scale,
        cmp_ratio=cmp_ratio,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
    )
