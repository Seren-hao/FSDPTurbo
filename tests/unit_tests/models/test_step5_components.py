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

"""CPU regressions for the standalone Step5 configuration and vision components."""

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from fsdp_turbo.models.step.step5 import Step5Processor, Step5VisionConfig, Step5VLConfig
from fsdp_turbo.models.step.step5.vision_encoder import Step5VisionEncoder


@pytest.mark.parametrize("use_cls_token", [False, True])
def test_step5_vision_encoder_interpolates_positions_and_backpropagates(use_cls_token):
    config = Step5VisionConfig(width=16, layers=1, heads=2, image_size=16, patch_size=4, use_cls_token=use_cls_token)
    encoder = Step5VisionEncoder(config)
    pixels = torch.randn(2, 3, 16, 12, requires_grad=True)
    features = encoder(pixels)

    assert features.shape == (2, 12, 16)
    features.square().mean().backward()
    assert torch.isfinite(pixels.grad).all()
    assert pixels.grad.count_nonzero() > 0
    assert encoder.conv1.weight.grad is not None
    assert encoder.positional_embedding.grad is not None


@pytest.mark.parametrize("image_size,crop_count", [((64, 64), 0), ((96, 48), 2)])
@pytest.mark.parametrize("tokenizer_kwargs", [{}, {"return_tensors": "pt"}])
def test_step5_processor_expands_overview_and_crop_image_tokens(image_size, crop_count, tokenizer_kwargs):
    multimodal_tokens = ["<im_patch>", "<im_start>", "<im_end>", "<patch_start>", "<patch_newline>", "<patch_end>"]
    vocabulary = {token: index for index, token in enumerate(["<unk>", "show", *multimodal_tokens])}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", additional_special_tokens=multimodal_tokens
    )
    config = Step5VLConfig(
        vision_config={"image_size": 16}, image_token_id=vocabulary["<im_patch>"], image_token_len=4, patch_token_len=2
    )
    processor = Step5Processor(tokenizer, config)
    image = Image.new("RGB", image_size, "red")
    result = processor(text="show <im_patch>", images=image, **tokenizer_kwargs)

    assert result["pixel_values"].shape == (1, 3, 16, 16)
    assert result["num_patches"].tolist() == [crop_count]
    assert (torch.as_tensor(result["input_ids"]) == processor.image_token_id).sum().item() == 4 + 2 * crop_count
    if crop_count:
        assert result["patch_pixel_values"].shape == (crop_count, 3, 504, 504)
    else:
        assert "patch_pixel_values" not in result
