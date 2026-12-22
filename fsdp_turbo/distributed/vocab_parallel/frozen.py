# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Restore immutable host embeddings from an indexed safetensors checkpoint."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from safetensors import safe_open

from fsdp_turbo.utils.log import print_rank

from .vocab_parallel import get_vp_modules

if TYPE_CHECKING:
    from collections.abc import Iterator

    from transformers import PretrainedConfig, PreTrainedModel

    from fsdp_turbo.fsdp_turbo_config import VPPlanConfig

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@contextmanager
def _collective_io(stage):
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    messages = [None] * dist.get_world_size()
    dist.all_gather_object(messages, f"{type(error).__name__}: {error}" if error is not None else None)
    if any(messages):
        raise RuntimeError(f"Frozen Host VP {stage} failed: {messages}") from error


def _index_checkpoint(directory, names):
    with (directory / "model.safetensors.index.json").open(encoding="utf-8") as index:
        weight_map = json.load(index)["weight_map"]
    ordinary = defaultdict(list)
    parts = {name: {} for name in names}
    for key, filename in weight_map.items():
        if Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise ValueError(f"Invalid checkpoint shard path: {filename}")
        path = directory / filename
        scope, _, field = key.rpartition(".")
        parent, _, suffix = scope.rpartition(".")
        if scope in parts:
            name, number = scope, 0
        elif parent in parts and re.fullmatch(r"shard_\d+", suffix):
            name, number = parent, int(suffix.removeprefix("shard_"))
        elif parent in parts:
            raise ValueError(f"Invalid frozen vocabulary key: {key}")
        else:
            ordinary[path].append(key)
            continue
        if field != "weight":
            raise ValueError(f"Unsupported frozen vocabulary field: {key}")
        if number in parts[name]:
            raise ValueError(f"Duplicate frozen vocabulary shard for {key}")
        parts[name][number] = (path, key)
    tables = {}
    for name, entries in parts.items():
        if not entries or sorted(entries) != list(range(len(entries))):
            raise ValueError(f"Missing frozen vocabulary shard for {name}")
        if len(entries) > 1 and entries[0][1] == f"{name}.weight":
            raise ValueError(f"Mixed whole and sharded vocabulary for {name}")
        tables[name] = tuple(entries[i] for i in range(len(entries)))
    return ordinary, tables


def _load_regular(model_cls, config, dtype, ordinary, tables):
    state = {}
    for path, keys in ordinary.items():
        with safe_open(path, framework="pt", device="cpu") as source:
            state.update((key, source.get_tensor(key)) for key in keys)
    # Zero-stride views preserve the expected shape without materializing complete tables.
    for name, table in tables.items():
        state[f"{name}.weight"] = torch.zeros((), dtype=dtype, device="cpu").expand(table.weight.shape)
    model, info = model_cls.from_pretrained(
        None, config=config, dtype=dtype, state_dict=state, use_kernels=False, output_loading_info=True
    )
    if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")):
        raise ValueError(f"Incomplete ordinary checkpoint load: {info}")
    return model


def load_frozen_vocab_model(
    model_cls: type[PreTrainedModel],
    config: PretrainedConfig,
    weights_path: str | Path,
    dtype: torch.dtype,
    plan: VPPlanConfig,
) -> PreTrainedModel:
    """Build a model with deferred BF16 host tables and ordinary weights on rank zero.

    All ranks must use the same frozen VP plan and immutable indexed checkpoint.
    Each selected embedding must be untied and stored as one weight or consecutive shard_N weights.
    Wrap the model with FSDPTurbo and synchronize its ordinary state before forward.
    Invalid checkpoint inputs raise RuntimeError on all ranks.
    """
    if not plan.freeze:
        raise ValueError("load_frozen_vocab_model requires vp_plan.freeze=True")
    with _collective_io("initialization"):
        with torch.device("meta"):
            model = model_cls(deepcopy(config)).eval()
        targets = set(get_vp_modules(model, plan))
        tables = {name: module for name, module in model.named_modules() if module in targets}
        references = Counter(id(param) for _, param in model.named_parameters(remove_duplicate=False))
        for name, table in tables.items():
            if references[id(table.weight)] != 1:
                raise ValueError(f"Frozen vocabulary requires an untied embedding: {name}")
        ordinary, parts = _index_checkpoint(Path(weights_path), tables)
        if dist.get_rank() == 0:
            model = _load_regular(model_cls, config, dtype, ordinary, tables)
        # Loading from a state dict clears the source used by HF generation config exporters.
        model.config.name_or_path = str(weights_path)
        for name, table in tables.items():
            embedding = model.get_submodule(name)
            # Plain tensors stay out of state_dict, .to() and the optimizer even before wrapping.
            shape = table.weight.shape
            del embedding.weight
            embedding.weight = torch.empty(shape, dtype=torch.bfloat16, device="meta")
            embedding._vp_frozen_parts = parts[name]
    return model


def _load_rows(embedding):
    local = embedding.weight.to_local()
    start = embedding._vp_vocab_start_index
    stop = start + local.size(0)
    offset = 0
    for path, group in groupby(embedding._vp_frozen_parts, key=itemgetter(0)):
        with safe_open(path, framework="pt", device="cpu") as source:
            for _, key in group:
                part = source.get_slice(key)
                shape = part.get_shape()
                if part.get_dtype() != "BF16" or len(shape) != 2 or not shape[0] or shape[1] != local.size(1):
                    raise ValueError(f"Invalid frozen table {key}: {shape}, {part.get_dtype()}")
                end = offset + shape[0]
                left, right = max(start, offset), min(stop, end)
                if left < right:
                    local[left - start : right - start].copy_(part[left - offset : right - offset])
                offset = end
    if offset != embedding.num_embeddings:
        raise ValueError(f"Expected {embedding.num_embeddings} vocabulary rows, found {offset}")


def _load_frozen_tables(embeddings: list[torch.nn.Embedding]) -> None:
    """Populate local CPU shards in place on every rank in the default process group.

    A read failure on any rank raises RuntimeError on all ranks.
    """
    with _collective_io("loading"):
        for embedding in embeddings:
            _load_rows(embedding)
    print_rank(logger.info, f"[Host VP] rank={dist.get_rank()} frozen CPU tables={len(embeddings)}")


def _iter_frozen_weights(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield original checkpoint keys and tensors on rank zero after ordinary weights.

    Other ranks yield nothing. The caller must propagate writer-side I/O errors.
    """
    if dist.get_rank() == 0:
        for embedding in model.modules():
            for path, key in vars(embedding).get("_vp_frozen_parts", ()):
                with safe_open(path, framework="pt", device="cpu") as source:
                    yield key, source.get_tensor(key)
