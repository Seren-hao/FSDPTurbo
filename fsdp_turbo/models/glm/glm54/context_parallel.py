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
"""Packed-TND KV-AllGather context parallelism helpers for GLM54 (GLM-Loop)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import (
    TNDPlan,
    TNDRuntime,
    is_tnd_batch,
)


@dataclass(frozen=True)
class LocalVisionItem:
    """Intersection of one global image with this CP rank's token slice."""

    image_idx: int
    patch_lo: int
    patch_hi: int
    local_token_positions: torch.Tensor  # 1-D int64 offsets into local inputs_embeds [0, T_local)
    local_feature_rows: torch.Tensor  # 1-D int64 rows into this image's visual features


@dataclass(frozen=True)
class LocalVisionPlan:
    """Per-rank multimodal vision execution plan for one packed TND batch."""

    items: tuple[LocalVisionItem, ...]
    dummy_pixel_values: torch.Tensor | None
    dummy_image_grid_thw: torch.Tensor | None


def infer_mm_token_type_ids(model, input_ids: torch.Tensor) -> torch.Tensor | None:
    """Infer multimodal token type mask (1=image, 2=video) from ``input_ids`` when omitted by collators."""
    config = getattr(model, "config", None)
    image_token_id = getattr(config, "image_token_id", None)
    video_token_id = getattr(config, "video_token_id", None)
    if image_token_id is None and video_token_id is None:
        return None
    mm_types = torch.zeros_like(input_ids)
    if image_token_id is not None:
        mm_types[input_ids == int(image_token_id)] = 1
    if video_token_id is not None:
        mm_types[input_ids == int(video_token_id)] = 2
    return mm_types


def _extract_tnd_cu_ends(kwargs: dict, total_len: int) -> tuple[list[int], bool]:
    """Extract validated cumulative document boundaries ``[0, ..., total_len]``.

    Supports both native ``actual_seq_len`` (end offsets without leading 0) and
    LLaMA-Factory / varlen ``cu_seqlens`` (cumulative offsets starting at 0).
    Returns ``(cu_ends, from_cu_seqlens)``.
    """
    actual_seq_len = kwargs.get("actual_seq_len")
    if actual_seq_len is not None:
        ends = [int(x) for x in actual_seq_len.reshape(-1).tolist()]
        if not ends or ends[0] <= 0 or any(b <= a for a, b in zip(ends[:-1], ends[1:])):
            raise ValueError(f"actual_seq_len must be non-empty and strictly increasing, got {ends}")
        if ends[-1] != total_len:
            raise ValueError(f"actual_seq_len must finish at packed length {total_len}; got {ends[-1]}")
        return [0, *ends], False

    cu_seqlens = kwargs.get("cu_seqlens")
    if cu_seqlens is not None:
        cu_ends = [int(x) for x in cu_seqlens.reshape(-1).tolist()]
        if len(cu_ends) < 2 or cu_ends[0] != 0 or any(b <= a for a, b in zip(cu_ends[:-1], cu_ends[1:])):
            raise ValueError(f"cu_seqlens must start at 0 and be strictly increasing, got {cu_ends}")
        if cu_ends[-1] != total_len:
            raise ValueError(f"cu_seqlens must finish at packed length {total_len}; got {cu_ends[-1]}")
        return cu_ends, True

    raise ValueError("GLM54 packed-TND requires either 'actual_seq_len' or 'cu_seqlens' in the batch.")


def _split_trailing_padding_segment(
    cu_ends: list[int], attention_mask: torch.Tensor | None
) -> tuple[list[int], int | None]:
    """Isolate trailing right-padding / fake keepalive tokens (attention_mask == 0) into a final segment.

    LLaMA-Factory's MultiModalDataCollatorForSeq2Seq folds right-padding and dummy image keepalive tokens
    into ``cu_seqlens[-1]``. Splitting any trailing zero-mask suffix out of the last real document prevents
    padding/fake tokens from attending to the last document and polluting its gradients.
    """
    if attention_mask is None or attention_mask.ndim != 2 or attention_mask.shape[0] != 1:
        return cu_ends, None
    total_len = cu_ends[-1]
    if attention_mask.shape[1] != total_len:
        return cu_ends, None
    nonzero = torch.nonzero(attention_mask[0] != 0, as_tuple=False)
    if nonzero.numel() == 0:
        return cu_ends, None
    valid_end = int(nonzero[-1].item()) + 1
    if cu_ends[-2] < valid_end < total_len:
        return [*cu_ends[:-1], valid_end, total_len], valid_end
    return cu_ends, None


def compute_packed_3d_position_ids(
    model,
    input_ids: torch.Tensor,
    cu_ends: list[int],
    mm_token_type_ids: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-document 3D MRoPE position_ids [3, 1, T] with each document starting at 0."""
    if input_ids.shape[0] != 1:
        raise ValueError(f"Packed TND expects batch size 1, got {tuple(input_ids.shape)}")
    device = input_ids.device
    if mm_token_type_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
        mm_token_type_ids = infer_mm_token_type_ids(model, input_ids)
    has_mm = (image_grid_thw is not None or video_grid_thw is not None) and mm_token_type_ids is not None
    if not has_mm:
        parts = [
            torch.arange(doc_end - doc_start, dtype=input_ids.dtype, device=device).view(1, 1, -1).expand(3, 1, -1)
            for doc_start, doc_end in zip(cu_ends[:-1], cu_ends[1:])
        ]
        return torch.cat(parts, dim=-1)

    img_cursor = 0
    vid_cursor = 0
    parts = []
    for doc_start, doc_end in zip(cu_ends[:-1], cu_ends[1:]):
        doc_ids = input_ids[:, doc_start:doc_end]
        doc_mm = mm_token_type_ids[:, doc_start:doc_end]
        doc_mm_list = doc_mm[0].tolist()
        # Count contiguous image (1) and video (2) spans within this document.
        n_img = 0
        n_vid = 0
        prev = 0
        for tok_type in doc_mm_list:
            if tok_type == 1 and prev != 1:
                n_img += 1
            elif tok_type == 2 and prev != 2:
                n_vid += 1
            prev = tok_type
        doc_img_grid = None
        if image_grid_thw is not None and n_img > 0:
            doc_img_grid = image_grid_thw[img_cursor : img_cursor + n_img]
            img_cursor += n_img
        doc_vid_grid = None
        if video_grid_thw is not None and n_vid > 0:
            doc_vid_grid = video_grid_thw[vid_cursor : vid_cursor + n_vid]
            vid_cursor += n_vid
        if doc_img_grid is None and doc_vid_grid is None:
            doc_pos = (
                torch.arange(doc_end - doc_start, dtype=input_ids.dtype, device=device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
            )
        else:
            doc_pos, _ = model.get_rope_index(
                doc_ids,
                mm_token_type_ids=doc_mm,
                image_grid_thw=doc_img_grid,
                video_grid_thw=doc_vid_grid,
                attention_mask=None,
            )
        parts.append(doc_pos)
    return torch.cat(parts, dim=-1)


def build_local_vision_plan(
    input_ids: torch.Tensor,
    image_token_id: int,
    spatial_merge_size: int,
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    local_start: int,
    local_end: int,
) -> LocalVisionPlan | None:
    """Map global image placeholder positions to this CP rank's local slice."""
    if pixel_values is None or image_grid_thw is None:
        return None
    if image_grid_thw.numel() == 0:
        return None

    merge_sq = spatial_merge_size * spatial_merge_size
    patch_counts = image_grid_thw.prod(dim=-1).tolist()
    token_counts = [int(pc) // merge_sq for pc in patch_counts]
    all_img_pos = torch.nonzero(input_ids[0] == image_token_id, as_tuple=False).squeeze(-1)
    expected_tokens = sum(token_counts)
    if all_img_pos.numel() != expected_tokens:
        raise ValueError(
            f"GLM54 packed-TND image token count mismatch: input_ids has {all_img_pos.numel()} "
            f"image tokens, but image_grid_thw expects {expected_tokens}."
        )

    items: list[LocalVisionItem] = []
    patch_offset = 0
    tok_offset = 0
    for img_idx, (p_cnt, t_cnt) in enumerate(zip(patch_counts, token_counts)):
        p_cnt = int(p_cnt)
        img_positions = all_img_pos[tok_offset : tok_offset + t_cnt]
        in_local = (img_positions >= local_start) & (img_positions < local_end)
        if bool(in_local.any().item()):
            local_feat_rows = torch.nonzero(in_local, as_tuple=False).squeeze(-1)
            local_tok_pos = img_positions[in_local] - local_start
            items.append(
                LocalVisionItem(
                    image_idx=img_idx,
                    patch_lo=patch_offset,
                    patch_hi=patch_offset + p_cnt,
                    local_token_positions=local_tok_pos,
                    local_feature_rows=local_feat_rows,
                )
            )
        patch_offset += p_cnt
        tok_offset += t_cnt

    first_p_cnt = int(patch_counts[0])
    return LocalVisionPlan(
        items=tuple(items),
        dummy_pixel_values=pixel_values[:first_p_cnt],
        dummy_image_grid_thw=image_grid_thw[:1],
    )


def merge_local_vision_embeds(
    glm54_model,
    inputs_embeds: torch.Tensor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    vision_plan: LocalVisionPlan,
    **kwargs: object,
) -> torch.Tensor:
    """Run vision encoder only on rank-intersecting images, with FSDP-safe dummy keepalive."""
    if not vision_plan.items:
        # Image-free rank must still invoke the vision tower so FSDP2 reduce-scatter stays balanced.
        dummy_out = glm54_model.get_image_features(
            vision_plan.dummy_pixel_values, vision_plan.dummy_image_grid_thw, return_dict=True, **kwargs
        )
        dummy_feats = torch.cat(dummy_out.pooler_output, dim=0)
        keep_alive = dummy_feats.sum().to(inputs_embeds.dtype) * 0.0
        return inputs_embeds + keep_alive

    local_pixels = torch.cat([pixel_values[item.patch_lo : item.patch_hi] for item in vision_plan.items], dim=0)
    local_grid = torch.stack([image_grid_thw[item.image_idx] for item in vision_plan.items], dim=0)
    vision_out = glm54_model.get_image_features(local_pixels, local_grid, return_dict=True, **kwargs)
    per_image_feats = vision_out.pooler_output

    all_pos = []
    all_rows = []
    keep_alive = inputs_embeds.new_zeros((), dtype=inputs_embeds.dtype)
    for item, feats in zip(vision_plan.items, per_image_feats):
        feats = feats.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        keep_alive = keep_alive + feats.sum() * 0.0
        all_pos.append(item.local_token_positions.to(device=inputs_embeds.device))
        all_rows.append(feats.index_select(0, item.local_feature_rows.to(device=feats.device)))

    pos = torch.cat(all_pos, dim=0)
    rows = torch.cat(all_rows, dim=0)
    flat = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
    out = flat.index_copy(0, pos, rows).view_as(inputs_embeds)
    return out + keep_alive


def split_glm54_tnd_batch(model, kwargs: dict) -> dict | None:
    """Prepare a packed-TND batch for GLM54: start TNDPlan, compute per-doc 3D MRoPE, slice inputs.

    Accepts either explicit ``sfa_layout='TND'`` + ``actual_seq_len`` or standard ``cu_seqlens``
    (e.g. from LLaMA-Factory ``MultiModalDataCollatorForSeq2Seq``).
    """
    if not is_tnd_batch(kwargs) and kwargs.get("cu_seqlens") is None:
        return None
    if kwargs.get("pixel_values_videos") is not None or kwargs.get("video_grid_thw") is not None:
        raise NotImplementedError(
            "GLM54 packed-TND context parallelism does not yet support video inputs "
            "(pixel_values_videos / video_grid_thw)."
        )
    runtime: TNDRuntime | None = getattr(model, "tnd_context_parallel", None)
    if runtime is None:
        raise RuntimeError("GLM54 received a packed-TND batch without an installed TNDRuntime.")

    input_ids = kwargs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"GLM54 packed-TND requires input_ids shaped [1, T], got {tuple(input_ids.shape)}")
    total_len = input_ids.shape[1]
    cu_ends, from_cu_seqlens = _extract_tnd_cu_ends(kwargs, total_len)
    cu_ends, valid_end = _split_trailing_padding_segment(cu_ends, kwargs.get("attention_mask"))

    runtime.start_batch(cu_ends)
    plan = runtime.plan
    keep = slice(plan.local_start, plan.local_end)

    glm_model = model.model
    image_grid_thw = kwargs.get("image_grid_thw")
    video_grid_thw = kwargs.get("video_grid_thw")
    pixel_values = kwargs.get("pixel_values")
    mm_token_type_ids = kwargs.get("mm_token_type_ids")
    if mm_token_type_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
        mm_token_type_ids = infer_mm_token_type_ids(glm_model, input_ids)

    # Recompute authoritative per-document 3D MRoPE when missing, non-3D, or supplied via cu_seqlens
    # (avoids collator postprocess_position_ids offset drift across multimodal document boundaries).
    full_pos = kwargs.get("position_ids")
    if full_pos is None or from_cu_seqlens or full_pos.ndim != 3:
        full_pos = compute_packed_3d_position_ids(
            glm_model,
            input_ids,
            cu_ends,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )
    local_pos = full_pos[..., keep].contiguous()

    vision_plan = build_local_vision_plan(
        input_ids=input_ids,
        image_token_id=int(glm_model.config.image_token_id),
        spatial_merge_size=int(glm_model.config.vision_config.spatial_merge_size),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        local_start=plan.local_start,
        local_end=plan.local_end,
    )
    runtime.shared["vision_plan"] = vision_plan
    runtime.shared["tnd_valid_end"] = valid_end

    sliced = dict(kwargs)
    sliced["input_ids"] = input_ids[:, keep].contiguous()
    sliced["position_ids"] = local_pos
    sliced["attention_mask"] = None
    if mm_token_type_ids is not None:
        sliced["mm_token_type_ids"] = mm_token_type_ids[:, keep].contiguous()
    # Keep full labels for globally shifted, document-masked CP loss.
    # Strip batch-only TND / collator metadata keys so HF forward kwargs remain clean.
    sliced.pop("sfa_layout", None)
    sliced.pop("actual_seq_len", None)
    sliced.pop("cu_seqlens", None)
    sliced.pop("rope_deltas", None)
    return sliced


def gather_tnd_prefix_kv(
    runtime: TNDRuntime,
    local_kv_packed: torch.Tensor,
    *,
    halo_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble per-document TND KV rows for this rank's local segments.

    Args:
        runtime: Active ``TNDRuntime`` with populated ``plan``.
        local_kv_packed: Local ``[1, T_local, C]`` pre-assembled KV tensor (e.g. latent|rope or key_index).
        halo_only: When ``True`` and ``plan.exchange_style == "halo_prefix"``, gather only the
            SWA left halo (``window - 1`` tokens) instead of the full document prefix.

    Returns:
        ``(kv_tnd, cu_q, cu_kv)`` where ``kv_tnd`` is ``[T_kv, C]`` and ``cu_q`` / ``cu_kv`` are
        1-D int32 cumulative length tensors ``[0, ..., T]`` on ``local_kv_packed.device``.
    """
    plan: TNDPlan = runtime.plan
    device = local_kv_packed.device

    if plan.world_size == 1:
        cu = torch.tensor(plan.cu_ends, dtype=torch.int32, device=device)
        return local_kv_packed[0].contiguous(), cu, cu

    if halo_only and plan.exchange_style == "halo_prefix":
        local_by_doc: dict[int, torch.Tensor] = {}
        offset = 0
        for seg in plan.docs:
            seg_len = seg.q_hi - seg.q_lo
            local_by_doc[seg.doc_id] = local_kv_packed[:, offset : offset + seg_len]
            offset += seg_len
        row_ranges = plan.row_ranges(1, prefix=False)
        gathered_by_doc = runtime.gather_document_rows(local_by_doc, 1, "raw")
        parts = []
        cu_q_list = [0]
        cu_kv_list = [0]
        for seg in plan.docs:
            buf_start = plan.buffer_start(seg)
            row_lo = row_ranges[seg.doc_id][0]
            part = gathered_by_doc[seg.doc_id][0, buf_start - row_lo : seg.q_hi - row_lo]
            parts.append(part)
            cu_q_list.append(cu_q_list[-1] + (seg.q_hi - seg.q_lo))
            cu_kv_list.append(cu_kv_list[-1] + part.shape[0])
        return (
            torch.cat(parts, dim=0).contiguous(),
            torch.tensor(cu_q_list, dtype=torch.int32, device=device),
            torch.tensor(cu_kv_list, dtype=torch.int32, device=device),
        )

    full_stream = runtime.gather_stream(local_kv_packed, ratio=1)  # [1, T_total, C]
    parts = []
    cu_q_list = [0]
    cu_kv_list = [0]
    for seg in plan.docs:
        doc_start = plan.cu_ends[seg.doc_id]
        part = full_stream[0, doc_start : doc_start + seg.q_hi]
        parts.append(part)
        cu_q_list.append(cu_q_list[-1] + (seg.q_hi - seg.q_lo))
        cu_kv_list.append(cu_kv_list[-1] + seg.q_hi)
    return (
        torch.cat(parts, dim=0).contiguous(),
        torch.tensor(cu_q_list, dtype=torch.int32, device=device),
        torch.tensor(cu_kv_list, dtype=torch.int32, device=device),
    )


def all_reduce_cp_scalar_detached(value: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Sum a detached scalar metric across the CP group without affecting autograd."""
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return value
    out = value.detach().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
    return out
