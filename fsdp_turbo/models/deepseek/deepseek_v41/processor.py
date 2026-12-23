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

"""Training processor for DeepSeek-V4.1 interleaved text and images."""

from __future__ import annotations

import io
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from .image_processor import (
    IMAGE_PLACEHOLDER,
    TEXT,
    load_image_bytes,
    num_image_tokens,
    plan_image_grid,
    prepare_vl_inputs,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from .model_args import ModelArgs

BEGIN_OF_SENTENCE = "<｜begin▁of▁sentence｜>"
END_OF_SENTENCE = "<｜end▁of▁sentence｜>"
SYSTEM_TOKEN = "<｜System｜>"  # nosec B105 - model vocabulary marker, not a credential
USER_TOKEN = "<｜User｜>"  # nosec B105 - model vocabulary marker, not a credential
ASSISTANT_TOKEN = "<｜Assistant｜>"  # nosec B105 - model vocabulary marker, not a credential
THINKING_START_TOKEN = "<think>"  # nosec B105
THINKING_END_TOKEN = "</think>"  # nosec B105 - model vocabulary marker, not a credential
IMAGE_TOKEN = "<｜deepseek_image｜>"  # nosec B105 - model vocabulary marker, not a credential


def prepare_deepseek_v41_tokenizer(tokenizer, model_args) -> bool:
    """Ensure the validation tokenizer uses the model's fixed image-token ID.

    Returns ``True`` when reserved tokens had to be added. Callers use this to
    disable Engram for the synthetic validation vocabulary.
    """
    image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
    if image_token_id is None:
        missing_before_image = model_args.image_token_id - len(tokenizer)
        if missing_before_image < 0:
            raise ValueError(
                "Tokenizer is missing the image token but its vocabulary already "
                "extends beyond the configured image_token_id."
            )
        reserved = [f"<｜reserved_image_prefix_{index}｜>" for index in range(missing_before_image)]
        tokenizer.add_special_tokens({"additional_special_tokens": reserved + [IMAGE_TOKEN]})
        image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        added_tokens = True
    else:
        added_tokens = False
    if image_token_id != model_args.image_token_id:
        raise ValueError(f"Image token id mismatch: tokenizer={image_token_id}, model={model_args.image_token_id}.")
    return added_tokens


def infer_seqlen(source_len: int, target_len: int, max_seq_length: int) -> tuple[int, int]:
    """Allocate a length budget to prompt and response, following MindSpeed-MM."""
    if target_len * 2 < max_seq_length:
        max_target_len = max_seq_length
    elif source_len * 2 < max_seq_length:
        max_target_len = max_seq_length - source_len
    else:
        max_target_len = int(max_seq_length * target_len / (source_len + target_len))

    new_target_len = min(max_target_len, target_len)
    new_source_len = min(max(max_seq_length - new_target_len, 0), source_len)
    return new_source_len, new_target_len


def _expanded_prefix_length(original_tokens, source_text, image_inputs, tokenizer):
    """Map a text prefix to the expanded stream, keeping boundary-spanning tokens in the suffix."""
    source_tokens = tokenizer.encode(source_text)
    plain_start = 0
    while (
        plain_start < len(original_tokens)
        and plain_start < len(source_tokens)
        and original_tokens[plain_start] == source_tokens[plain_start]
    ):
        plain_start += 1
    image_count = source_text.count(IMAGE_PLACEHOLDER)
    return plain_start + sum(len(image.types) - 1 for image in image_inputs[:image_count])


class OversizedDocumentError(ValueError):
    """A document exceeds the token budget after multimodal processing or alignment."""


def _truncate_vl_example(prompt, tokens, token_types, image_inputs, tokenizer, max_seq_length):
    """Apply the SFT token budget without splitting a DeepSeek image span."""
    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")
    if len(tokens) <= max_seq_length:
        return tokens, token_types, image_inputs

    # The closing tag inside a reasoning answer is part of the target.
    delimiter = ASSISTANT_TOKEN + THINKING_END_TOKEN
    thinking = ASSISTANT_TOKEN + THINKING_START_TOKEN
    if prompt.rfind(thinking) > prompt.rfind(delimiter):
        delimiter = thinking
    images = image_inputs or []
    marker_start = prompt.rfind(delimiter)
    source_len = len(tokens)
    if marker_start >= 0:
        original_tokens = tokenizer.encode(prompt)
        source_text = prompt[: marker_start + len(delimiter)]
        source_len = _expanded_prefix_length(original_tokens, source_text, images, tokenizer)
    # Images inside an assistant response are uncommon; treat the full sample
    # as a source sequence so that every image can be kept atomically.
    if any(image.start + len(image.types) > source_len for image in images):
        source_len = len(tokens)
    target_len = len(tokens) - source_len
    source_budget, _ = infer_seqlen(source_len, target_len, max_seq_length)

    protected = set()
    for image in images:
        protected.update(range(image.start, image.start + len(image.types)))
    if target_len:
        suffix_len = len(tokenizer.encode(delimiter, add_special_tokens=False))
        protected.update(range(max(0, source_len - suffix_len), source_len))

    minimum_target = int(target_len > 0)
    if len(protected) + minimum_target > max_seq_length:
        raise OversizedDocumentError(
            "DeepSeek-V4.1 image spans and chat delimiters exceed max_seq_length; "
            "reduce the number or size of images, or increase max_seq_length."
        )
    source_budget = max(source_budget, len(protected))
    source_budget = min(source_budget, max_seq_length - minimum_target)
    target_budget = min(target_len, max_seq_length - source_budget)

    closing_start = prompt.rfind(THINKING_END_TOKEN)
    if delimiter == thinking and closing_start > marker_start and target_budget < target_len:
        # A standalone closing tag may tokenize differently from the same tag in context.
        prefix = prompt[:closing_start]
        tail_start = max(source_len, _expanded_prefix_length(original_tokens, prefix, images, tokenizer))
        tail_length = len(tokens) - tail_start
        if len(protected) + tail_length > max_seq_length:
            raise OversizedDocumentError("Thinking delimiters and final answer exceed max_seq_length.")
        target_budget = max(target_budget, tail_length)
        source_budget = max_seq_length - target_budget
        reasoning_end = source_len + target_budget - tail_length
        tokens = tokens[:reasoning_end] + tokens[tail_start:]
        token_types = token_types[:reasoning_end] + token_types[tail_start:]

    keep_source = set(protected)
    for index in range(source_len):
        if len(keep_source) >= source_budget:
            break
        keep_source.add(index)
    kept_indices = sorted(keep_source)
    new_tokens = [tokens[index] for index in kept_indices] + tokens[source_len : source_len + target_budget]
    new_types = [token_types[index] for index in kept_indices] + token_types[source_len : source_len + target_budget]
    new_images = [replace(image, start=bisect_left(kept_indices, image.start)) for image in images]
    return new_tokens, new_types, new_images or None


def _render_content(content) -> str:
    if isinstance(content, str):
        return content
    rendered_parts = []
    for content_part in content or []:
        if not isinstance(content_part, dict):
            continue
        if content_part.get("type") in {"image", "image_url"}:
            rendered_parts.append(IMAGE_PLACEHOLDER)
        elif content_part.get("type") == "text":
            rendered_parts.append(content_part.get("text", ""))
    return "\n\n".join(rendered_parts)


def _format_assistant_response(content: str, reasoning_content: str | None = None) -> tuple[str, str]:
    """Return the prompt marker and supervised response for a thinking-enabled turn.

    Plain answers retain the non-thinking marker. A leading inline block and a
    separate reasoning field are mutually exclusive. Reject incomplete blocks.
    """
    if reasoning_content is not None and not isinstance(reasoning_content, str):
        raise ValueError("reasoning_content must be a string or null.")
    inline = content.lstrip()
    if inline.startswith(THINKING_START_TOKEN):
        if reasoning_content:
            raise ValueError("Provide either reasoning_content or an inline <think> block, not both.")
        reasoning_content, closing, content = inline.removeprefix(THINKING_START_TOKEN).partition(THINKING_END_TOKEN)
        if not closing:
            raise ValueError("Unclosed <think> block.")
    elif not reasoning_content:
        return THINKING_END_TOKEN, content
    if any(
        tag in field for field in (reasoning_content, content) for tag in (THINKING_START_TOKEN, THINKING_END_TOKEN)
    ):
        raise ValueError("Unexpected <think> delimiter in reasoning_content or answer.")
    return THINKING_START_TOKEN, reasoning_content + THINKING_END_TOKEN + content


def _render_chat_parts(messages, enable_thinking):
    prompt_parts = [BEGIN_OF_SENTENCE]
    for message_index, message in enumerate(messages):
        role = message.get("role")
        content = _render_content(message.get("content", ""))
        if role == "system":
            prompt_parts.extend((SYSTEM_TOKEN, content))
        elif role == "user":
            prompt_parts.extend((USER_TOKEN, content))
            next_role = messages[message_index + 1].get("role") if message_index + 1 < len(messages) else None
            if next_role in {None, "assistant"}:
                prompt_parts.append(ASSISTANT_TOKEN)
                if not enable_thinking:
                    prompt_parts.append(THINKING_END_TOKEN)
                elif next_role is None:
                    prompt_parts.append(THINKING_START_TOKEN)
        elif role == "assistant":
            if enable_thinking:
                marker, content = _format_assistant_response(content, message.get("reasoning_content"))
                prompt_parts.append(marker)
            prompt_parts.extend((content, END_OF_SENTENCE))
        else:
            raise ValueError(f"Unsupported DeepSeek-V4.1 training role: {role!r}.")
    return prompt_parts


def encode_chat_messages(messages: Sequence[dict], *, enable_thinking: bool = False) -> str:
    """Render V4.1 chat turns, retaining the non-thinking template by default.

    With thinking enabled, supply either assistant reasoning_content or a leading
    <think>...</think> block. Plain replies use the original </think> prefix.
    A trailing user turn opens <think> in thinking mode and ends it otherwise.

    Raises:
        ValueError: For unsupported roles, non-string reasoning, conflicting
            annotations or a malformed leading reasoning block.
    """
    return "".join(_render_chat_parts(messages, enable_thinking))


def encode_sft_turn(messages: Sequence[dict], *, enable_thinking: bool = False) -> tuple[str, str]:
    """Split a chat into prompt and final answer for answer-only SFT labels.

    Accepts the same annotations as encode_chat_messages. The prompt includes
    the template marker. The target includes reasoning when present, the answer
    and the end-of-sentence marker. A missing final assistant raises ValueError.
    """
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("SFT requires a final assistant message.")
    parts = _render_chat_parts(messages, enable_thinking)
    return "".join(parts[:-2]), "".join(parts[-2:])


class DeepSeekV41Processor:
    """Convert chat records and images into the reference model's VL inputs."""

    preserves_image_marker_positions = True
    supports_image_safe_truncation = True
    supports_empty_image_batch = True

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, model_args: ModelArgs, *, enable_thinking: bool = False
    ) -> None:
        """Use the original template unless enabled. Non-boolean settings raise ValueError."""
        if not isinstance(enable_thinking, bool):
            raise ValueError("enable_thinking must be a boolean.")
        self.enable_thinking = enable_thinking
        self.assistant_fields = ("reasoning_content",) if enable_thinking else ()
        self.template_fingerprint = "deepseek_v41_thinking" if enable_thinking else ""
        self.tokenizer = tokenizer
        self.model_args = model_args
        self.image_token_id = model_args.image_token_id

    def measure_document(self, text: str, images: Sequence[object] | None = None) -> int:
        """Return the unaligned token count of one rendered document without decoding image pixels.

        The count matches ``__call__(text=text, images=images, truncation=False)``:
        every image placeholder is replaced by the span that ``plan_image_grid``
        and ``num_image_tokens`` predict, but pixels are never decoded, row
        breaks are not inserted and no truncation is applied.

        Args:
            text: prompt rendered by ``encode_chat_messages`` /
                ``apply_chat_template``.
            images: image records accepted by ``load_image_bytes`` (paths, bytes,
                PIL images, official DeepSeek records).

        Returns:
            The unaligned token count,
            ``len(encoded) - placeholder_count + sum(image_spans)``.

        Raises:
            ValueError: the encoded text holds a different number of image
                placeholders than ``images``, or images are given while the
                model has no vision tower, the same contract as
                :func:`prepare_vl_inputs`.
        """
        from PIL import Image

        encoded = self.tokenizer.encode(text)
        placeholder_count = sum(token == self.model_args.image_token_id for token in encoded)
        image_records = list(images or [])
        if placeholder_count != len(image_records):
            raise ValueError(f"Found {placeholder_count} image tokens but got {len(image_records)} images.")
        if placeholder_count and not self.model_args.vision_enabled:
            raise ValueError("The model has no enabled vision tower.")
        image_tokens = 0
        for image_record in image_records:
            with Image.open(io.BytesIO(load_image_bytes(image_record))) as image:
                width, height = image.width, image.height
            n_llm_h, n_llm_w, _, _ = plan_image_grid(width, height, self.model_args)
            image_tokens += num_image_tokens(n_llm_h, n_llm_w)
        return len(encoded) - placeholder_count + image_tokens

    def apply_chat_template(
        self,
        messages: Sequence[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
    ) -> str | list[int]:
        """Return rendered text or token IDs using the processor default unless overridden.

        See encode_chat_messages for annotation formats, trailing user behavior
        and ValueError conditions. The override applies to this call only.
        """
        del add_generation_prompt
        prompt = encode_chat_messages(
            messages, enable_thinking=self.enable_thinking if enable_thinking is None else enable_thinking
        )
        return self.tokenizer.encode(prompt) if tokenize else prompt

    def __call__(
        self,
        *,
        text,
        images=None,
        padding="longest",
        truncation=True,
        max_length=None,
        return_tensors="pt",
        **processor_inputs,
    ):
        del processor_inputs
        if return_tensors != "pt":
            raise ValueError("DeepSeekV41Processor only supports return_tensors='pt'.")
        prompts = [text] if isinstance(text, str) else list(text)
        flattened_images = list(images or [])
        image_offset = 0
        token_sequences = []
        token_type_sequences = []
        batch_image_inputs = []

        for prompt in prompts:
            image_count = prompt.count(IMAGE_PLACEHOLDER)
            prompt_images = flattened_images[image_offset : image_offset + image_count]
            image_offset += image_count
            tokens, token_types, image_inputs = prepare_vl_inputs(
                prompt,
                prompt_images,
                self.tokenizer,
                self.model_args,
            )
            if truncation and max_length is not None:
                tokens, token_types, image_inputs = _truncate_vl_example(
                    prompt,
                    tokens,
                    token_types,
                    image_inputs,
                    self.tokenizer,
                    max_length,
                )
            token_sequences.append(tokens)
            token_type_sequences.append(token_types)
            batch_image_inputs.append(image_inputs)

        if image_offset != len(flattened_images):
            raise ValueError(
                f"Prompts contain {image_offset} image placeholders but received {len(flattened_images)} images."
            )
        if padding != "longest":
            raise ValueError("DeepSeekV41Processor currently requires padding='longest'.")

        padded_length = max(len(tokens) for tokens in token_sequences)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("The tokenizer must define pad_token_id or eos_token_id.")

        input_ids = []
        attention_masks = []
        token_types = []
        for tokens, sequence_token_types in zip(token_sequences, token_type_sequences):
            padding_length = padded_length - len(tokens)
            input_ids.append(tokens + [pad_token_id] * padding_length)
            attention_masks.append([1] * len(tokens) + [0] * padding_length)
            token_types.append(sequence_token_types + [TEXT] * padding_length)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "token_types": torch.tensor(token_types, dtype=torch.long),
            "images": batch_image_inputs,
        }


__all__ = [
    "DeepSeekV41Processor",
    "encode_chat_messages",
    "encode_sft_turn",
    "prepare_deepseek_v41_tokenizer",
]
