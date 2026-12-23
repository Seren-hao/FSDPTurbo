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

import json
import sys
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from PIL import Image

from examples.deepseek_v41.data_process import pack_deepseek_v41_tnd as pack
from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import IMAGE_PLACEHOLDER


def _run_pack(
    tmp_path, monkeypatch, documents, policy, *, same_path=False, enable_thinking=False, max_length=65, tokenizer=None
):
    source = tmp_path / "input.jsonl"
    output = source if same_path else tmp_path / "output.jsonl"
    source.write_text("".join(json.dumps(doc) + "\n" for doc in documents), encoding="utf-8")
    config = Path(pack.__file__).parents[1] / "model_config" / "config_full_bf16.json"
    args = pack.build_deepseek_v41_model_args(config_path=config)
    if tokenizer is None:
        tokenizer = Mock(pad_token_id=0, unk_token_id=1)
    tokenizer.convert_tokens_to_ids.return_value = args.image_token_id
    tokenizer.encode.side_effect = lambda text, **kwargs: (
        [args.image_token_id] if IMAGE_PLACEHOLDER in text else [2] * len(text)
    )
    monkeypatch.setattr(pack.PreTrainedTokenizerFast, "from_pretrained", lambda path: tokenizer)
    argv = [
        "pack_deepseek_v41_tnd.py",
        "--input",
        str(source),
        "--output",
        str(output),
        "--config-path",
        str(config),
        "--tokenizer",
        "unused",
        "--max-seq-length",
        str(max_length),
        "--oversized-document-policy",
        policy,
    ]
    if enable_thinking:
        argv.append("--enable-thinking")
    monkeypatch.setattr(sys, "argv", argv)
    pack.main()
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("enabled", [False, True])
def test_offline_thinking_flag_controls_rendering_and_pack_lengths(tmp_path, monkeypatch, capsys, enabled):
    document = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "trace", "content": "4"},
        ]
    }
    response = "<think>trace</think>4" if enabled else "</think>4"
    expected = f"<｜begin▁of▁sentence｜><｜User｜>q<｜Assistant｜>{response}<｜end▁of▁sentence｜>"
    # The test tokenizer emits one token per character, aligned to two tokens.
    aligned = len(expected) + len(expected) % 2
    tokenizer = Mock(pad_token_id=0, unk_token_id=1)
    rows = _run_pack(
        tmp_path,
        monkeypatch,
        [document, document],
        "error",
        enable_thinking=enabled,
        max_length=150,
        tokenizer=tokenizer,
    )
    assert tokenizer.encode.call_args_list == [call(expected), call(expected)]
    per_pack = 1 if enabled else 2
    assert rows == [{"documents": [document] * per_pack, "sfa_layout": "TND"}] * (2 // per_pack)
    assert f"Maximum packed tokens: {aligned * per_pack}" in capsys.readouterr().out


@pytest.mark.parametrize("with_image", [True, False])
def test_oversized_document_policy(tmp_path, monkeypatch, capsys, with_image):
    if with_image:
        path = tmp_path / "image.png"
        Image.new("RGB", (512, 512)).save(path)
        oversized = {"messages": [{"role": "user", "content": "<image>"}], "images": [str(path)]}
    else:
        # A 65-token truncated text sequence rounds up to 66 for compression.
        oversized = {"messages": [{"role": "assistant", "content": "x" * 100}]}
    short = {"messages": [{"role": "assistant", "content": "ok"}]}
    documents = [oversized, short]
    with pytest.raises(ValueError, match="max_seq_length"):
        _run_pack(tmp_path, monkeypatch, documents, "error")
    assert _run_pack(tmp_path, monkeypatch, documents, "skip") == [{"documents": [short], "sfa_layout": "TND"}]
    assert "Skipped oversized documents: 1" in capsys.readouterr().out


def test_skip_rejects_invalid_image_count(tmp_path, monkeypatch):
    invalid = {"messages": [{"role": "user", "content": "<image>"}], "images": []}
    with pytest.raises(ValueError, match="markers"):
        _run_pack(tmp_path, monkeypatch, [invalid], "skip")


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_pack_preserves_input_alias(tmp_path, monkeypatch, alias):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "output.jsonl"
    source.touch()
    if alias == "symlink":
        output.symlink_to(source)
    elif alias == "hardlink":
        output.hardlink_to(source)
    document = {"messages": [{"role": "assistant", "content": "ok"}]}
    with pytest.raises(SystemExit, match="2"):
        _run_pack(tmp_path, monkeypatch, [document], "error", same_path=alias == "same")
    assert source.read_text(encoding="utf-8") == json.dumps(document) + "\n"


def test_pack_replaces_output_only_on_success(tmp_path, monkeypatch):
    output = tmp_path / "output.jsonl"
    output.write_text("previous\n", encoding="utf-8")
    output.chmod(0o600)
    short = {"messages": [{"role": "assistant", "content": "ok"}]}
    invalid = {"messages": [{"role": "user", "content": "<image>"}], "images": []}
    with pytest.raises(ValueError, match="markers"):
        _run_pack(tmp_path, monkeypatch, [short, short, invalid], "skip")
    assert output.read_text(encoding="utf-8") == "previous\n"
    assert set(tmp_path.iterdir()) == {tmp_path / "input.jsonl", output}
    assert _run_pack(tmp_path, monkeypatch, [short], "error") == [{"documents": [short], "sfa_layout": "TND"}]
    assert output.stat().st_mode & 0o777 == 0o600


def test_thinking_template_preserves_multiturn_and_image_positions():
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import DeepSeekV41Processor

    processor = DeepSeekV41Processor(Mock(), Mock(), enable_thinking=True)
    messages = [
        {"role": "user", "content": "left<image>right"},
        {"role": "assistant", "reasoning_content": "trace", "content": "answer"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "plain"},
    ]
    rendered = pack._render_multimodal_record(messages, ["sample.png"], processor, "images")
    assert rendered["text"] == (
        "<｜begin▁of▁sentence｜><｜User｜>left\n\n<｜deepseek_image｜>\n\nright"
        "<｜Assistant｜><think>trace</think>answer<｜end▁of▁sentence｜>"
        "<｜User｜>next<｜Assistant｜></think>plain<｜end▁of▁sentence｜>"
    )
    assert "<｜Assistant｜></think>answer" in processor.apply_chat_template(messages, enable_thinking=False)
    messages[1] = {"role": "assistant", "content": "<think>trace</think>answer"}
    assert pack._render_multimodal_record(messages, ["sample.png"], processor, "images") == rendered


@pytest.mark.parametrize("layout", ["TND", "BSND", None])
def test_thinking_labels_and_length(layout):
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import DeepSeekV41Processor
    from fsdp_turbo.training.dataloader import _MultimodalCollator

    tokenizer = Mock(pad_token_id=0, unk_token_id=1)
    tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode())
    tokenizer.convert_tokens_to_ids.return_value = 1000
    processor = DeepSeekV41Processor(
        tokenizer, Mock(image_token_id=1000, compress_ratios=(2,), max_seq_len=4096), enable_thinking=True
    )
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "reasoning_content": "trace", "content": "4"},
    ]
    document = pack._render_multimodal_record(messages, [], processor, "images")
    collator = _MultimodalCollator(processor, "images", max_seq_length=4096)
    batch = collator([{"documents": [document], "sfa_layout": layout}] if layout else [document])
    assert batch["attention_mask"].sum().item() == processor.measure_document(document["text"])
    assert "<｜Assistant｜><think>trace</think>4" in bytes(batch["labels"][batch["labels"] != -100].tolist()).decode()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()


def test_thinking_rejects_ambiguous_annotations():
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import encode_chat_messages

    for response in (
        {"content": "<think>unfinished"},
        {"content": "<think>first</think>answer", "reasoning_content": "second"},
        {"content": "answer", "reasoning_content": 123},
        {"content": "<think>first</think><think>second</think>answer"},
    ):
        with pytest.raises(ValueError, match="reasoning_content|<think>"):
            encode_chat_messages(
                [{"role": "user", "content": "question"}, {"role": "assistant", **response}], enable_thinking=True
            )


@pytest.mark.parametrize("merge", [None, "standalone", "with_answer"])
def test_thinking_truncation_keeps_closing_tag_and_final_answer(merge):
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import DeepSeekV41Processor, OversizedDocumentError

    tokenizer = Mock(pad_token_id=0, unk_token_id=1)

    def encode(text, **kwargs):
        # Model a tag that tokenizes differently alone or next to the answer.
        if merge == "standalone" and text == "</think>":
            return [1]
        if merge == "with_answer":
            text = text.replace("</think>a", "\x01")
        return list(map(ord, text))

    tokenizer.encode.side_effect = encode
    tokenizer.convert_tokens_to_ids.return_value = 1000
    processor = DeepSeekV41Processor(tokenizer, Mock(image_token_id=1000), enable_thinking=True)
    prompt = processor.apply_chat_template(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "reasoning_content": "x" * 200, "content": "answer"},
        ]
    )
    batch = processor(text=prompt, max_length=100)
    rendered = "".join(map(chr, batch["input_ids"][0].tolist()))
    assert len(rendered) == 100
    rendered = rendered.replace("\x01", "</think>a")
    assert rendered.count("<｜Assistant｜><think>") == 1
    assert "<｜Assistant｜><think>x" in rendered
    assert rendered.endswith("</think>answer<｜end▁of▁sentence｜>")
    minimum = encode("<｜Assistant｜><think></think>answer<｜end▁of▁sentence｜>")
    batch = processor(text=prompt, max_length=len(minimum))
    assert batch["input_ids"][0].tolist() == minimum
    with pytest.raises(OversizedDocumentError):
        processor(text=prompt, max_length=len(minimum) - 1)


def test_thinking_sft_split_keeps_history_in_prompt():
    from fsdp_turbo.models.deepseek.deepseek_v41 import encode_sft_turn
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import encode_chat_messages

    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "plain"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "reasoning_content": "trace", "content": "4"},
    ]
    prompt, target = encode_sft_turn(messages, enable_thinking=True)
    assert prompt.endswith("<｜Assistant｜><think>")
    assert target == "trace</think>4<｜end▁of▁sentence｜>"
    assert prompt + target == encode_chat_messages(messages, enable_thinking=True)
    with pytest.raises(ValueError, match="final assistant"):
        encode_sft_turn(messages[:-1], enable_thinking=True)
