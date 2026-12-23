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
"""DCP checkpoint tests for Host Engram tables when optimizer state is skipped.

The owner-local shards use dotted ``weight.vp_shard_XXXXX_of_YYYYY`` keys, which
the generic model conversion cannot walk, so model-only saves and loads must keep
routing the table through the Engram optimizer hooks.
"""

from datetime import datetime
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.multiprocessing import spawn

from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam, EngramOptimizer
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import (
    HostOffloadEngram,
    TorchHostOffloadEngram,
)
from fsdp_turbo.training.checkpoint import Checkpointer

_EMBEDDING_DIM = 128
_NUM_EMBEDDINGS = 64
_CHECKPOINT_FIELDS = ("global_step", "consumed_samples", "dataset_fingerprint")


class _FakeVpMesh:
    """Stand-in for the one-dimensional VP mesh consumed by ``_checkpoint_suffix``."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def get_local_rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _OptimizerFactory:
    """Minimal factory with the interface ``EngramOptimizer`` expects."""

    def create(self, name: str, parameters, **kwargs):
        if name == "ActiveRowAdam":
            return ActiveRowAdam(parameters, lr=kwargs["lr"], betas=kwargs["betas"], eps=kwargs["eps"])
        return torch.optim.AdamW(parameters, lr=kwargs["lr"], betas=kwargs["betas"], eps=kwargs["eps"])


class _TinyModel(nn.Module):
    """Dense embedding plus one VP-sharded Host Engram table."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, _EMBEDDING_DIM)
        self.table = HostOffloadEngram(
            _NUM_EMBEDDINGS,
            _EMBEDDING_DIM,
            layer_id=0,
            pin_memory=False,
        )
        # Host weights stay on the meta device until FSDPTurbo shards them over VP.
        self.table.weight = nn.Parameter(
            torch.randn(
                self.table.num_embeddings,
                _EMBEDDING_DIM,
                dtype=torch.bfloat16,
                generator=torch.Generator().manual_seed(seed),
            )
        )
        self.table.mesh = _FakeVpMesh(0, 2)


@pytest.fixture(scope="module", autouse=True)
def _single_rank_process_group(tmp_path_factory):
    """DCP requires a process group even for a single-rank save/load."""
    if dist.is_initialized():
        yield
        return
    store = dist.FileStore(str(tmp_path_factory.mktemp("dcp_store") / "store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _build(seed: int = 0):
    model = _TinyModel(seed)
    optimizer = EngramOptimizer(
        model,
        [model.table],
        "adamw",
        optimizer_factory=_OptimizerFactory(),
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return model, optimizer


def _checkpoint_dir(root) -> str:
    candidates = [path for path in root.iterdir() if path.is_dir()]
    assert len(candidates) == 1, candidates
    return str(candidates[0])


class _LegacyCheckpointOptimizer:
    def __init__(self):
        self.marker = 0

    def dcp_state_dict(self, model):
        return {"model": model.state_dict(), "optim": {"marker": self.marker}}

    def load_dcp_state_dict(self, state_dict, model, *, strict):
        model.load_state_dict(state_dict["model"], strict=strict)
        self.marker = state_dict["optim"]["marker"]


def _check_two_owner_restore(rank, rendezvous, root):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = nn.Module()
        model.dense = nn.Linear(2, 2)
        model.table = TorchHostOffloadEngram(2048, 4, layer_id=0, pin_memory=False)
        model.table.shard_(mesh)
        optimizer = EngramOptimizer(
            model,
            [model.table],
            "adamw",
            optimizer_factory=_OptimizerFactory(),
            lr=1e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        with torch.no_grad():
            model.dense.weight.fill_(3)
            model.dense.bias.zero_()
            model.table.weight.fill_(rank + 1)
            model.table.weight[0].fill_(rank + 4)
        expected = model.table.weight.detach().clone()
        ckpt = Checkpointer(str(root), save_optim=True, load_optim=False)
        with patch("fsdp_turbo.training.checkpoint.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 1, 0, 0, rank)
            ckpt.save(model, optimizer, None, 1)
        checkpoint_dir = _checkpoint_dir(root)
        assert checkpoint_dir == str(root / "20260101-000000-checkpoint-1")
        with torch.no_grad():
            model.dense.weight.zero_()
            model.table.weight.zero_()
        fresh = EngramOptimizer(
            model,
            [model.table],
            "adamw",
            optimizer_factory=_OptimizerFactory(),
            lr=1e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        ckpt.load(checkpoint_dir, model, fresh, None, strict=True)
        assert torch.equal(model.table.weight, expected)
        assert torch.all(model.dense.weight == 3)
        assert not fresh.sparse_optimizer.state and not fresh.dense_optimizer.state
    finally:
        dist.destroy_process_group()


def test_two_owner_checkpoint_restores_each_shard(tmp_path):
    spawn(_check_two_owner_restore, args=((tmp_path / "store").as_uri(), tmp_path / "ckpt"), nprocs=2)
