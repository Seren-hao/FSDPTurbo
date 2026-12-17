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

from enum import Enum


class ActivationStrategy(Enum):
    """How one activation is kept, offloaded or rebuilt."""

    KEEP = "keep"
    OFFLOAD_HOST = "offload_host"
    RECOMPUTE = "recompute"


class ActivationState(Enum):
    """Lifecycle state of one atomic activation unit."""

    CAPTURING = "capturing"
    RESIDENT = "resident"
    DISCARDING = "discarding"
    DISCARDED = "discarded"
    PREFETCHING = "prefetching"
    RECUPERATING = "recuperating"
    FAILED = "failed"
    RELEASED = "released"


class TensorRole(Enum):
    """Role of one tensor inside a multi-tensor activation."""

    SAVED = "saved"


class DiscardTiming(Enum):
    """When the plan may discard an activation."""

    LAYER_END = "layer_end"
    FORWARD_END = "forward_end"
    NEVER = "never"
