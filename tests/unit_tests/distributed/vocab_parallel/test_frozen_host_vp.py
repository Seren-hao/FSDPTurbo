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

"""Two-rank CPU round trip for frozen, unevenly sharded vocabulary tables."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from transformers import LlamaConfig, LlamaForCausalLM

from fsdp_turbo.distributed.vocab_parallel import load_frozen_vocab_model, vocab_parallelize_modules
from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPTurboConfig, VPPlanConfig

_TABLE = "model.embed_tokens"


def _run_worker(rank: int, directory: Path, config: LlamaConfig, vp_size: int) -> None:
    dist.init_process_group(
        "gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        plan = VPPlanConfig(apply_modules=[_TABLE], host_by_cpu=True, prefetch=True, freeze=True)
        distributed = DistributedConfig(vocab_parallel_size=vp_size, vocab_fully_shard_parallel_size=1, vp_plan=plan)
        cfg = FSDPTurboConfig(distributed=distributed)
        assert cfg.distributed.vp_plan is plan
        assert _TABLE in cfg.distributed.fsdp_plan.ignored_modules
        mesh = init_device_mesh("cpu", (distributed.vocab_data_parallel_size, vp_size), mesh_dim_names=("vdp", "vp"))
        model = load_frozen_vocab_model(LlamaForCausalLM, config, directory, torch.float32, plan)
        table = model.get_submodule(_TABLE)
        assert table.weight.is_meta and f"{_TABLE}.weight" not in model.state_dict()
        vocab_parallelize_modules(model, mesh["vp"], plan)
        full = torch.arange(104, dtype=torch.bfloat16).reshape(13, 8)
        expected = full if vp_size == 1 else full.chunk(2)[rank]
        torch.testing.assert_close(table.weight.to_local(), expected)
        assert not list(table.parameters()) and not table.state_dict()
        ids = torch.tensor([0, 6, 7, 12, rank])
        rows = table.vp_prefetch(ids)()
        assert not rows.requires_grad
        torch.testing.assert_close(rows, full[ids])

        turbo = SimpleNamespace(model=model)
        assert not list(FSDPTurbo.export_hf_weights(turbo, []))
        exported = dict(FSDPTurbo.export_hf_weights(turbo, [], include_frozen_vocab=True))
        if rank == 0:
            actual = torch.cat([exported[f"{_TABLE}.shard_{i}.weight"] for i in range(3)])
            torch.testing.assert_close(actual, full)
        else:
            assert not exported

        # One worker losing access must not strand its peers in the next collective.
        source = directory if rank == 0 else directory / "missing"
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            load_frozen_vocab_model(LlamaForCausalLM, config, source, torch.float32, plan)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("vp_size", [1, 2])
def test_frozen_host_vp_round_trip(tmp_path: Path, vp_size: int) -> None:
    """Load replicated or sharded frozen rows independently of checkpoint boundaries."""
    config = LlamaConfig(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    state = LlamaForCausalLM(config).state_dict()
    del state[f"{_TABLE}.weight"]
    save_file(state, tmp_path / "model.safetensors")
    index = dict.fromkeys(state, "model.safetensors")
    parts = torch.arange(104, dtype=torch.bfloat16).reshape(13, 8).split([3, 6, 4])
    for i in (2, 0, 1):
        key = f"{_TABLE}.shard_{i}.weight"
        index[key] = f"part-{2 - i}.safetensors"
        save_file({key: parts[i]}, tmp_path / index[key])
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    torch.multiprocessing.spawn(_run_worker, args=(tmp_path, config, vp_size), nprocs=2)
