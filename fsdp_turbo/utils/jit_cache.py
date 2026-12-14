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
"""Per-rank JIT compilation cache isolation helpers."""

import os
from pathlib import Path
import socket
import tempfile

from fsdp_turbo.utils.env import get_local_rank

_CATLASS_CACHE_DIR_ENV = "CATLASS_DSL_CACHE_DIR"
_ISOLATED_CATLASS_CACHE_DIR: Path | None = None


def ensure_catlass_cache_dir() -> Path:
    """Ensure CATLASS_DSL_CACHE_DIR points to a per-rank directory to avoid JIT races.

    Only configures the cache path and creates the directory; it does not import
    ``catlass`` or trigger kernel compilation. When ``CATLASS_DSL_CACHE_DIR`` is
    unset, a node-local directory under the system temp directory is chosen per
    local rank. When ``CATLASS_DSL_CACHE_DIR`` is set externally, a
    ``<hostname>_rank_<LOCAL_RANK>`` subdirectory is derived so ranks on shared
    filesystems (such as NFS) do not overwrite each other's intermediate
    compilation artifacts.

    Returns:
        The resolved per-rank CATLASS DSL cache directory.
    """
    global _ISOLATED_CATLASS_CACHE_DIR
    configured = os.environ.get(_CATLASS_CACHE_DIR_ENV, "").strip() or None
    if _ISOLATED_CATLASS_CACHE_DIR is not None and configured == str(_ISOLATED_CATLASS_CACHE_DIR):
        return _ISOLATED_CATLASS_CACHE_DIR

    local_rank = get_local_rank()

    if configured is not None:
        base_dir = Path(configured).expanduser().resolve()
        suffix = f"{socket.gethostname()}_rank_{local_rank}" if local_rank >= 0 else None
        target_dir = base_dir if (suffix is None or base_dir.name == suffix) else base_dir / suffix
    else:
        base_dir = Path(tempfile.gettempdir()) / "catlass_dsl_cache"
        rank_tag = f"rank_{local_rank}" if local_rank >= 0 else "rank_0"
        target_dir = base_dir / rank_tag

    target_dir.mkdir(parents=True, exist_ok=True)
    os.environ[_CATLASS_CACHE_DIR_ENV] = str(target_dir)
    _ISOLATED_CATLASS_CACHE_DIR = target_dir
    return target_dir


__all__ = ["ensure_catlass_cache_dir"]
