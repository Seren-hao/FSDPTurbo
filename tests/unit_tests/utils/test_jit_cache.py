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
"""Unit tests for per-rank CATLASS DSL JIT cache isolation."""

import os
from pathlib import Path
import socket
import tempfile

import pytest

from fsdp_turbo.utils import jit_cache


@pytest.fixture(autouse=True)
def reset_jit_cache_state(monkeypatch):
    monkeypatch.setattr(jit_cache, "_ISOLATED_CATLASS_CACHE_DIR", None)
    monkeypatch.delenv("CATLASS_DSL_CACHE_DIR", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)


def test_default_uses_node_local_tmp_per_local_rank(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("LOCAL_RANK", "3")

    resolved = jit_cache.ensure_catlass_cache_dir()

    expected = tmp_path / "catlass_dsl_cache" / "rank_3"
    assert resolved == expected
    assert resolved.is_dir()
    assert os.environ["CATLASS_DSL_CACHE_DIR"] == str(expected)


def test_configured_shared_dir_derives_hostname_rank_subdir(monkeypatch, tmp_path):
    shared_root = tmp_path / "nfs_catlass_cache"
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(shared_root))
    monkeypatch.setenv("LOCAL_RANK", "1")

    resolved = jit_cache.ensure_catlass_cache_dir()

    expected = shared_root.resolve() / f"{socket.gethostname()}_rank_1"
    assert resolved == expected
    assert resolved.is_dir()
    assert os.environ["CATLASS_DSL_CACHE_DIR"] == str(expected)


def test_configured_shared_dir_isolates_same_local_rank_across_hosts(monkeypatch, tmp_path):
    shared_root = tmp_path / "shared_nfs"
    monkeypatch.setenv("LOCAL_RANK", "2")

    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(shared_root))
    monkeypatch.setattr(socket, "gethostname", lambda: "node0")
    node0_dir = jit_cache.ensure_catlass_cache_dir()

    monkeypatch.setattr(jit_cache, "_ISOLATED_CATLASS_CACHE_DIR", None)
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(shared_root))
    monkeypatch.setattr(socket, "gethostname", lambda: "node1")
    node1_dir = jit_cache.ensure_catlass_cache_dir()

    assert node0_dir == shared_root.resolve() / "node0_rank_2"
    assert node1_dir == shared_root.resolve() / "node1_rank_2"
    assert node0_dir != node1_dir
    assert node0_dir.is_dir() and node1_dir.is_dir()


def test_configured_dir_preserved_outside_distributed(monkeypatch, tmp_path):
    custom_dir = tmp_path / "single_process_cache"
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(custom_dir))

    resolved = jit_cache.ensure_catlass_cache_dir()

    assert resolved == custom_dir.resolve()
    assert resolved.is_dir()


def test_pre_isolated_dir_is_not_nested_again(monkeypatch, tmp_path):
    pre_isolated = tmp_path / "cache" / f"{socket.gethostname()}_rank_5"
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(pre_isolated))
    monkeypatch.setenv("LOCAL_RANK", "5")

    first = jit_cache.ensure_catlass_cache_dir()
    second = jit_cache.ensure_catlass_cache_dir()

    assert first == pre_isolated.resolve()
    assert second == first


def test_idempotent_across_repeated_calls(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("LOCAL_RANK", "0")

    first = jit_cache.ensure_catlass_cache_dir()
    second = jit_cache.ensure_catlass_cache_dir()

    assert first == second == Path(tmp_path) / "catlass_dsl_cache" / "rank_0"
