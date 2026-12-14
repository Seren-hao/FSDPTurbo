# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Step-5 multimodal preprocessing.

Image splitting and placeholder handling are adapted from StepFun's Apache-2.0
licensed Step-3.7 processor:
https://huggingface.co/stepfun-ai/Step-3.7-Flash/blob/main/processing_step3.py
Step-5 uses the same released vision geometry and special-token contract, but
its public BF16 checkpoint does not ship an AutoProcessor configuration.
Keeping the processor here makes the
training path independent of remote custom code and prevents AutoProcessor
from silently falling back to a text tokenizer.
"""

from __future__ import annotations

from itertools import product
from math import ceil

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers.feature_extraction_utils import BatchFeature
from transformers import PreTrainedTokenizerBase, BatchEncoding

from .configuration import Step5VLConfig


MAX_IMAGE_SIZE = 3024


class Step5VisionProcessor:
    """Normalize and resize overview and crop images on CPU."""

    def __init__(self, image_size: int = 728, patch_size: int = 504) -> None:
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                ),
            ]
        )
        self.patch_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
                transforms.Resize(
                    (patch_size, patch_size),
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                ),
            ]
        )

    def __call__(self, image: Image.Image, *, is_patch: bool = False) -> torch.Tensor:
        """Normalize and resize an overview image or a crop."""
        transform = self.patch_transform if is_patch else self.transform
        return transform(image).unsqueeze(0)


class ImagePatcher:
    """Create Step-5's dynamic non-overlapping high-resolution crops."""

    @staticmethod
    def determine_window_size(long_side: int, short_side: int) -> int:
        """Choose the crop window or return zero for overview-only images."""
        if long_side <= 728:
            return short_side if long_side / short_side > 1.5 else 0
        return min(short_side, 504) if long_side / short_side > 4 else 504

    @staticmethod
    def slide_window(
        width: int,
        height: int,
        sizes: list[tuple[int, int]],
        steps: list[tuple[int, int]],
        image_rate_threshold: float = 0.6,
    ) -> tuple[list[tuple[int, int, int, int]], tuple[int, int]]:
        """Return crop boxes and their grid dimensions."""
        if not 0 <= image_rate_threshold <= 1:
            raise ValueError("image_rate_threshold must be between zero and one")
        windows = []
        x_num = y_num = 0
        for (size_w, size_h), (step_w, step_h) in zip(sizes, steps):
            x_num = 1 if width <= size_w else ceil((width - size_w) / step_w + 1)
            x_start = [step_w * index for index in range(x_num)]
            if len(x_start) > 1 and x_start[-1] + size_w > width:
                x_start[-1] = width - size_w

            y_num = 1 if height <= size_h else ceil((height - size_h) / step_h + 1)
            y_start = [step_h * index for index in range(y_num)]
            if len(y_start) > 1 and y_start[-1] + size_h > height:
                y_start[-1] = height - size_h

            starts = np.array(list(product(y_start, x_start)), dtype=int)
            starts[:, [0, 1]] = starts[:, [1, 0]]
            windows.append(np.concatenate([starts, starts + (size_w, size_h)], axis=1))

        boxes = np.concatenate(windows, axis=0)
        result = [(int(box[0]), int(box[1]), int(box[2] - box[0]), int(box[3] - box[1])) for box in boxes]
        return result, (x_num, y_num)

    @staticmethod
    def square_pad(image: Image.Image) -> Image.Image:
        """Pad to a square with the original image at the top left."""
        width, height = image.size
        if width == height:
            return image
        size = max(width, height)
        padded = Image.new(image.mode, (size, size), 0)
        padded.paste(image, (0, 0))
        return padded

    @staticmethod
    def get_image_size_for_padding(width: int, height: int) -> tuple[int, int]:
        """Return the size after padding very narrow images."""
        ratio = width / height
        if min(height, width) < 32 and (ratio > 4 or ratio < 0.25):
            size = max(height, width)
            return size, size
        return width, height

    @staticmethod
    def get_image_size_for_preprocess(width: int, height: int) -> tuple[int, int]:
        """Limit the longest side while preserving the aspect ratio."""
        if max(height, width) > MAX_IMAGE_SIZE:
            scale = MAX_IMAGE_SIZE / max(height, width)
            width, height = int(width * scale), int(height * scale)
        return width, height

    @staticmethod
    def get_image_size_for_crop(width: int, height: int, window_size: int) -> tuple[int, int]:
        """Align image dimensions to the crop window grid."""
        width_ratio = width / window_size
        height_ratio = height / window_size
        if width_ratio >= 1:
            decimal = width_ratio - width // window_size
            width_ratio = int(width_ratio) + 1 if decimal > 0.2 else int(width_ratio)
            width = window_size * width_ratio
        if height_ratio >= 1:
            decimal = height_ratio - height // window_size
            height_ratio = int(height_ratio) + 1 if decimal > 0.2 else int(height_ratio)
            height = window_size * height_ratio
        return int(width), int(height)

    def get_num_patches(self, width: int, height: int) -> tuple[int, int]:
        """Count crops and rows that require a newline token."""
        width, height = self.get_image_size_for_padding(width, height)
        width, height = self.get_image_size_for_preprocess(width, height)
        window = self.determine_window_size(max(height, width), min(height, width))
        if window == 0:
            return 0, 0
        width, height = self.get_image_size_for_crop(width, height, window)
        boxes, (x_num, _) = self.slide_window(width, height, [(window, window)], [(window, window)])
        full_rows = (len(boxes) - 1) // x_num + 1
        if boxes and len(boxes) % x_num == 0:
            full_rows -= 1
        return len(boxes), full_rows

    def __call__(self, image: Image.Image) -> tuple[Image.Image, list[Image.Image], list[bool] | None]:
        """Return an overview, its crops, and crop row boundaries."""
        width, height = image.size
        padded_width, padded_height = self.get_image_size_for_padding(width, height)
        if (padded_width, padded_height) != (width, height):
            image = self.square_pad(image)
            width, height = image.size

        resized_width, resized_height = self.get_image_size_for_preprocess(width, height)
        image = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        window = self.determine_window_size(max(resized_height, resized_width), min(resized_height, resized_width))
        if window == 0:
            return image, [], None

        crop_width, crop_height = self.get_image_size_for_crop(resized_width, resized_height, window)
        crop_image = (
            image.resize((crop_width, crop_height), Image.Resampling.BILINEAR)
            if (crop_width, crop_height) != (resized_width, resized_height)
            else image
        )
        boxes, (x_num, _) = self.slide_window(
            crop_width,
            crop_height,
            [(window, window)],
            [(window, window)],
        )
        patches = [
            crop_image.crop((x, y, x + patch_width, y + patch_height)) for x, y, patch_width, patch_height in boxes
        ]
        newline_indices = [index for index in range(len(patches)) if (index + 1) % x_num == 0]
        if newline_indices and newline_indices[-1] == len(patches) - 1:
            newline_indices.pop()
        newlines = [index in newline_indices for index in range(len(patches))]
        return image, patches, newlines or None


class Step5Processor:
    """Bind the Step-5 tokenizer to its image and placeholder preprocessing."""

    image_token = "<im_patch>"  # nosec B105
    preserves_image_marker_positions = True
    supports_image_safe_truncation = True

    def __init__(self, tokenizer: PreTrainedTokenizerBase, config: Step5VLConfig) -> None:
        self.tokenizer = tokenizer
        self.image_size = config.vision_config.image_size
        self.patch_size = 504
        self.num_image_feature_size = config.image_token_len
        self.num_patch_feature_size = config.patch_token_len
        self.image_preprocessor = Step5VisionProcessor(self.image_size, self.patch_size)
        self.patcher = ImagePatcher()
        self._validate_tokenizer(config.image_token_id)

    def _validate_tokenizer(self, configured_image_token_id: int) -> None:
        required = [
            self.image_token,
            "<im_start>",
            "<im_end>",
            "<patch_start>",
            "<patch_newline>",
            "<patch_end>",
        ]
        vocabulary = self.tokenizer.get_vocab()
        missing = [token for token in required if token not in vocabulary]
        if missing:
            raise ValueError(f"Step-5 tokenizer is missing multimodal tokens: {missing}")
        if vocabulary[self.image_token] != configured_image_token_id:
            raise ValueError(
                "Step-5 config/tokenizer image token mismatch: "
                f"config={configured_image_token_id}, tokenizer={vocabulary[self.image_token]}"
            )

    @property
    def image_token_id(self) -> int:
        """Return the tokenizer ID for visual feature placeholders."""
        return self.tokenizer.convert_tokens_to_ids(self.image_token)

    def apply_chat_template(
        self, *args: object, **kwargs: object
    ) -> str | list[str] | list[int] | list[list[int]] | torch.Tensor | BatchEncoding:
        """Render or tokenize conversations using the bound tokenizer template."""
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    @staticmethod
    def _replace_placeholder(text: str, replacements: list[str]) -> str:
        parts = text.split(Step5Processor.image_token)
        if len(parts) - 1 != len(replacements):
            raise ValueError(
                "The number of <im_patch> placeholders does not match the number of images: "
                f"placeholders={len(parts) - 1}, images={len(replacements)}"
            )
        result = [parts[0]]
        for replacement, suffix in zip(replacements, parts[1:]):
            result.extend((replacement, suffix))
        return "".join(result)

    def _image_replacement(self, num_patches: int, newline_mask: list[bool] | None) -> str:
        image_features = self.image_token * self.num_image_feature_size
        result = []
        for index in range(num_patches):
            patch_features = self.image_token * self.num_patch_feature_size
            result.append(f"<patch_start>{patch_features}<patch_end>")
            if newline_mask and newline_mask[index]:
                result.append("<patch_newline>")
        result.append(f"<im_start>{image_features}<im_end>")
        return "".join(result)

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: Image.Image | list[Image.Image] | None = None,
        return_tensors: str | None = None,
        **tokenizer_kwargs: object,
    ) -> BatchFeature | BatchEncoding:
        """Tokenize text and add overview and crop inputs when images are present."""
        texts = [] if text is None else [text] if isinstance(text, str) else list(text)
        image_list = [] if images is None else [images] if isinstance(images, Image.Image) else list(images)
        if not image_list:
            return self.tokenizer(
                texts,
                return_tensors=return_tensors,
                **tokenizer_kwargs,
            )
        if not all(isinstance(image, Image.Image) for image in image_list):
            raise TypeError("Step-5 processor expects PIL images from the multimodal collator")
        images_per_text = [item.count(self.image_token) for item in texts]
        if sum(images_per_text) != len(image_list):
            raise ValueError(
                "The number of <im_patch> placeholders does not match the images "
                "in the multimodal batch: "
                f"placeholders={sum(images_per_text)}, images={len(image_list)}"
            )

        overview_tensors = []
        patch_tensors = []
        num_patches = []
        replacements = []
        expected_feature_tokens = 0
        for image in image_list:
            overview, patches, newline_mask = self.patcher(image.convert("RGB"))
            overview_tensors.append(self.image_preprocessor(overview))
            patch_tensors.extend(self.image_preprocessor(patch, is_patch=True) for patch in patches)
            num_patches.append(len(patches))
            replacements.append(self._image_replacement(len(patches), newline_mask))
            expected_feature_tokens += self.num_image_feature_size + len(patches) * self.num_patch_feature_size

        rendered_texts = []
        image_offset = 0
        for sample_text, image_count in zip(texts, images_per_text):
            rendered_texts.append(
                self._replace_placeholder(sample_text, replacements[image_offset : image_offset + image_count])
            )
            image_offset += image_count
        text_inputs = self.tokenizer(
            rendered_texts,
            return_tensors=return_tensors,
            **tokenizer_kwargs,
        )
        input_ids = text_inputs["input_ids"]
        image_token_id = self.image_token_id
        if isinstance(input_ids, list):
            actual_feature_tokens = sum(sequence.count(image_token_id) for sequence in input_ids)
        else:
            actual_feature_tokens = int((input_ids == image_token_id).sum())
        if actual_feature_tokens != expected_feature_tokens:
            raise ValueError(
                "Step-5 tokenization truncated or altered image placeholders: "
                f"expected={expected_feature_tokens}, actual={actual_feature_tokens}. "
                "Increase data.max_seq_length or reduce the number/resolution of images."
            )

        image_inputs: dict[str, torch.Tensor] = {
            "pixel_values": torch.cat(overview_tensors),
            "num_patches": torch.tensor(num_patches, dtype=torch.long),
        }
        if patch_tensors:
            image_inputs["patch_pixel_values"] = torch.cat(patch_tensors)
        return BatchFeature(
            {**text_inputs, **image_inputs},
            tensor_type=return_tensors,
        )


__all__ = ["ImagePatcher", "Step5Processor", "Step5VisionProcessor"]
