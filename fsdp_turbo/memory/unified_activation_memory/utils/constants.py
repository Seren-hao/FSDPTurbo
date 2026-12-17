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

DEFAULT_HOST_CHUNK_MB = 16
DEFAULT_HOST_CHUNK_BYTES = DEFAULT_HOST_CHUNK_MB * 1024**2
DEFAULT_HOST_PINNED_MAX_BYTES = 64 * 1024**3
DEFAULT_HOST_SEGMENT_BYTES = 4 * 1024**3
#: Packed activation span alignment; 512 B keeps Ascend DMA fast.
SPAN_ALIGNMENT = 512
