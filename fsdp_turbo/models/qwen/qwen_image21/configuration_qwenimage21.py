# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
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


# Configuration fields shared with Hugging Face Diffusers' transformer_qwenimage21.py.
# Local changes: standalone config and legacy n_head compatibility.

from transformers import PretrainedConfig


class QwenImage21Config(PretrainedConfig):
    """DiT architecture fields from the official Qwen-Image 2.1 checkpoint."""

    model_type = "qwenimage21_dit"

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: int | None = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int | None = None,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        eps: float = 1e-6,
        causal_condition: bool = True,
        *,
        n_head: int | None = None,
        **kwargs: object,
    ) -> None:
        """Configure the DiT, accepting ``n_head`` as a legacy input alias.

        ``num_attention_heads`` takes precedence over ``n_head``. The head count
        defaults to 32 when both fields are omitted.
        """
        if num_attention_heads is None:
            num_attention_heads = 32 if n_head is None else n_head
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.attention_head_dim = attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.context_in_dim = context_in_dim
        self.mlp_ratio = mlp_ratio
        self.axes_dims_rope = tuple(axes_dims_rope)
        self.eps = eps
        self.causal_condition = causal_condition
