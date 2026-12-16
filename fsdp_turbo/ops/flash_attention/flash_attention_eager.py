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

"""Portable, differentiable implementation of the native attention contract."""

import torch

from fsdp_turbo.ops.registry import register_op


def _to_bnsd(tensor, layout, heads):
    if layout == "BNSD":
        return tensor
    if layout == "SBH":
        tensor = tensor.transpose(0, 1)
    if layout in ("BSH", "SBH"):
        tensor = tensor.unflatten(-1, (heads, -1))
    return tensor.transpose(1, 2)


def _from_bnsd(tensor, layout):
    if layout == "BNSD":
        return tensor
    tensor = tensor.transpose(1, 2).contiguous()
    if layout in ("BSH", "SBH"):
        tensor = tensor.flatten(-2)
    return tensor.transpose(0, 1) if layout == "SBH" else tensor


def _attention(query, key, value, mask, pse, scale, keep_prob, keep, inner_precise, sink, invalid_rows):
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    scores = query.float() @ key.float().transpose(-1, -2)
    if pse is not None:
        if pse.ndim == 4 and pse.shape[-2] == 1024 and query.shape[-2] > 1024:
            rows = torch.arange(query.shape[-2], device=query.device) - (query.shape[-2] - 1024)
            pse = pse[..., :1, :].float() + rows[:, None] * (pse[..., 1:2, :].float() - pse[..., :1, :].float())
        scores = scores + pse.float()
    scores = scores * scale
    if mask is not None:
        scores = scores + mask.to(scores.dtype) * -torch.finfo(torch.float32).max
    maximum = scores.amax(-1, keepdim=True)
    probabilities = (scores - maximum).exp()
    total = probabilities.sum(-1, keepdim=True)
    if sink is not None:
        sink = sink.reshape(1, -1, 1, 1)
        new_max = torch.maximum(maximum, sink)
        probabilities = probabilities * (maximum - new_max).exp()
        total = total * (maximum - new_max).exp() + (sink - new_max).exp()
        maximum = new_max
    probabilities = probabilities / total
    if mask is not None and (inner_precise >= 2 or invalid_rows):
        empty = mask.all(-1, keepdim=True)
        probabilities = probabilities.masked_fill(empty, 0)
        maximum = maximum.masked_fill(empty, -torch.finfo(torch.float32).max)
        total = total.masked_fill(empty, torch.finfo(torch.float32).max)
    if keep is not None:
        probabilities = probabilities * keep.reshape(probabilities.shape) / keep_prob
    else:
        probabilities = torch.nn.functional.dropout(probabilities, p=1.0 - keep_prob, training=True)
    output = probabilities.to(query.dtype) @ value
    return output, maximum.detach(), total.detach()


def _sparse_mask(mask, mode, q_len, k_len, pre, next_, prefix, device):
    if mask is None:
        return None
    if mode in (0, 1, 5):
        return mask[..., :q_len, :k_len].bool()
    row = torch.arange(q_len, device=device)[:, None]
    col = torch.arange(k_len, device=device)[None, :]
    if mode == 2:
        return col > row
    center = row + k_len - q_len
    if mode == 3:
        return col > center
    if mode == 4:
        return (col < center - pre) | (col > center + next_)
    return (col > center) & (col >= torch.as_tensor(prefix, device=device).reshape(-1, 1, 1, 1))


@register_op("flash_attention", "eager")
def flash_attention_eager(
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
    """Evaluate native layouts and real softmax statistics using portable Torch ops.

    Computation runs on the current stream. ``gen_mask_parallel`` does not
    create a separate producer stream; ``sync`` synchronizes the device when
    requested. Internal dropout uses PyTorch's global generator and returns
    zero seed/offset placeholders; explicit seed/offset replay is unsupported.
    An external mask is unpacked least-significant bit first without consuming
    random state; its seed/offset are returned as caller-supplied metadata.
    """
    if dropout_mask is None and (seed != 0 or offset != 0):
        raise ValueError("eager internal dropout does not support seed/offset; use torch.manual_seed")
    layout = input_layout.upper()
    if padding_mask is not None:
        raise ValueError("padding_mask is unsupported by the native contract")
    if not 0 < keep_prob <= 1:
        raise ValueError("keep_prob must be in (0, 1]")
    if layout not in ("BSH", "SBH", "BNSD", "BSND", "TND"):
        raise ValueError(f"Unsupported input_layout: {input_layout}")
    if softmax_layout not in ("", "TND") or (softmax_layout and layout != "TND"):
        raise ValueError("softmax_layout='TND' requires input_layout='TND'")
    if sparse_mode not in (range(9) if layout == "TND" else range(7)) or (layout == "TND" and sparse_mode == 5):
        raise ValueError("Unsupported sparse_mode for this input_layout")
    if layout == "TND":
        if actual_seq_qlen is None or actual_seq_kvlen is None or len(actual_seq_qlen) != len(actual_seq_kvlen):
            raise ValueError("TND requires paired cumulative sequence endpoints")
        ends = list(zip(actual_seq_qlen, actual_seq_kvlen))
        numels = sum(head_num * (qe - qs) * (ke - ks) for (qs, ks), (qe, ke) in zip([(0, 0)] + ends[:-1], ends))
        while ends and ends[-1] == (0, 0):
            ends.pop()
    else:
        kv_heads = (
            key.shape[-1] // (query.shape[-1] // head_num)
            if layout in ("BSH", "SBH")
            else key.shape[1 if layout == "BNSD" else 2]
        )
        query, key, value = (_to_bnsd(t, layout, h) for t, h in ((query, head_num), (key, kv_heads), (value, kv_heads)))
        numels = query.shape[0] * head_num * query.shape[2] * key.shape[2]
    keep = None
    if keep_prob < 1 and dropout_mask is not None:
        bits = torch.arange(8, dtype=torch.uint8)
        keep = ((dropout_mask.cpu().flatten()[:, None] >> bits) & 1).flatten()[:numels].to(query.device)
    if layout != "TND":
        mask = _sparse_mask(
            atten_mask, sparse_mode, query.shape[2], key.shape[2], pre_tockens, next_tockens, prefix, query.device
        )
        output, maximum, total = _attention(
            query,
            key,
            value,
            mask,
            pse,
            scale,
            keep_prob,
            keep,
            inner_precise,
            sink,
            sparse_mode == 3 and query.shape[2] > key.shape[2],
        )
        output = _from_bnsd(output, layout)
    else:
        outputs, maxima, totals = [], [], []
        cursor = 0
        starts = [(0, 0)] + ends[:-1]
        for batch, ((qs, ks), (qe, ke)) in enumerate(zip(starts, ends)):
            if qe <= qs:
                continue
            q = query[qs:qe].transpose(0, 1).unsqueeze(0)
            k = key[ks:ke].transpose(0, 1).unsqueeze(0)
            v = value[ks:ke].transpose(0, 1).unsqueeze(0)
            count = head_num * (qe - qs) * (ke - ks)
            mode = sparse_mode
            if mode == 7:
                mode = 4 if batch == len(ends) - 1 else 3
            elif mode == 8:
                mode = 4 if batch == 0 else 2
            mask = _sparse_mask(
                atten_mask,
                mode,
                qe - qs,
                ke - ks,
                pre_tockens,
                next_tockens,
                None if prefix is None else prefix[batch : batch + 1],
                query.device,
            )
            bias = None
            if pse is not None:
                bias = pse[batch : batch + 1] if pse.ndim == 4 and pse.shape[0] > 1 else pse
                if pse.ndim == 1:
                    bias = pse[cursor : cursor + count].reshape(1, head_num, qe - qs, ke - ks)
            out, maximum, total = _attention(
                q,
                k,
                v,
                mask,
                bias,
                scale,
                keep_prob,
                None if keep is None else keep[cursor : cursor + count],
                inner_precise,
                sink,
                sparse_mode == 3 and qe - qs > ke - ks,
            )
            outputs.append(out.squeeze(0).transpose(0, 1))
            maxima.append(maximum.squeeze(0).transpose(0, 1) if softmax_layout else maximum.reshape(-1, 1))
            totals.append(total.squeeze(0).transpose(0, 1) if softmax_layout else total.reshape(-1, 1))
            cursor += count
        output = torch.cat(outputs)
        maximum = torch.cat(maxima).reshape(-1, head_num, 1)
        total = torch.cat(totals).reshape(-1, head_num, 1)
        # Native trailing batches have unspecified values; use zeros for them.
        if output.shape[0] < query.shape[0]:
            padding = (0, 0, 0, 0, 0, query.shape[0] - output.shape[0])
            output, maximum, total = (torch.nn.functional.pad(t, padding) for t in (output, maximum, total))
    maximum = maximum.expand(*maximum.shape[:-1], 8).contiguous()
    total = total.expand(*total.shape[:-1], 8).contiguous()
    if sync and query.device.type != "cpu":
        torch.accelerator.synchronize()
    # Preserve the native signed-int64 representation of external mask metadata.
    seed = seed if seed < 1 << 63 else seed - (1 << 64)
    return output, maximum, total, query.new_empty(0), seed, offset, numels


@register_op("causal_flash_attention", "eager")
def causal_flash_attention_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Evaluate BNSD bottom-right causal attention with standard SDPA dropout."""
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    mask = None
    if is_causal and query.shape[-2] != key.shape[-2]:
        q_length, kv_length = query.shape[-2], key.shape[-2]
        mask = torch.ones(q_length, kv_length, device=query.device, dtype=torch.bool).tril(kv_length - q_length)
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        scale=scaling,
        dropout_p=dropout,
        is_causal=is_causal and mask is None,
    )
