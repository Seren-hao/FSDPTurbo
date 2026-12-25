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

"""Internal helpers shared by sparse indexer and sparse attention operators."""

import torch
import torch.nn.functional as F


def as_int_list(sequence: list[int] | torch.Tensor) -> list[int]:
    """Convert cumulative sequence endpoints to a Python list of ints."""
    return [int(item) for item in (sequence.tolist() if isinstance(sequence, torch.Tensor) else sequence)]


def doc_ranges(
    actual_query_ends: list[int] | torch.Tensor,
    actual_key_ends: list[int] | torch.Tensor,
) -> list[tuple[int, int, int, int]]:
    """Pair cumulative query and key document endpoints into ``(q_start, q_end, k_start, k_end)`` ranges."""
    query_ends = as_int_list(actual_query_ends)
    key_ends = as_int_list(actual_key_ends)
    if len(query_ends) != len(key_ends):
        raise ValueError(f"Mismatched TND document counts: query={len(query_ends)} vs key={len(key_ends)}")
    ranges: list[tuple[int, int, int, int]] = []
    query_start = key_start = 0
    for query_end, key_end in zip(query_ends, key_ends):
        ranges.append((query_start, query_end, key_start, key_end))
        query_start, key_start = query_end, key_end
    return ranges


def causal_selected_mask(indices: torch.Tensor, key_length: int, query_length: int) -> torch.Tensor:
    """Decode ``-1``-padded selected key indices into a causal ``[query_length, key_length]`` boolean mask."""
    mask = torch.zeros((query_length, key_length + 1), dtype=torch.bool, device=indices.device)
    in_bounds = (indices >= 0) & (indices < key_length)
    positions = torch.where(in_bounds, indices.long(), torch.full_like(indices, key_length, dtype=torch.long))
    mask.scatter_(1, positions, True)
    mask = mask[:, :key_length]
    query_positions = torch.arange(query_length, device=indices.device).unsqueeze(1) + (key_length - query_length)
    key_positions = torch.arange(key_length, device=indices.device).unsqueeze(0)
    return mask & (key_positions <= query_positions)


def as_npu_nd(tensor: torch.Tensor, npu_module: object) -> torch.Tensor:
    """Return a contiguous row-major ND (ACL_FORMAT_ND=2) tensor required by ``flashinfer.glm_v5``."""
    contiguous_tensor = tensor.detach().contiguous()
    if contiguous_tensor.device.type == "npu":
        get_format = getattr(npu_module, "get_npu_format", None)
        if get_format is not None and int(get_format(contiguous_tensor)) != 2:
            contiguous_tensor = npu_module.npu_format_cast(contiguous_tensor, 2)
    return contiguous_tensor


def pad_sparse_indices_2048(sparse_indices: torch.Tensor, npu_module: object) -> torch.Tensor:
    """Pad trailing top-k index width to 2048 with ``-1`` and ensure ND format on NPU."""
    indices = sparse_indices.detach().to(torch.int32)
    topk_width = indices.shape[-1]
    if topk_width < 2048:
        indices = F.pad(indices, (0, 2048 - topk_width), value=-1)
    return as_npu_nd(indices, npu_module)
