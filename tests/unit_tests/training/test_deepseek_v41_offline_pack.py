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
from unittest.mock import Mock

import pytest
from PIL import Image

from examples.deepseek_v41.data_process import pack_deepseek_v41_tnd as pack
from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import IMAGE_PLACEHOLDER


def _run_pack(tmp_path, monkeypatch, documents, policy, *, same_path=False):
    source = tmp_path / "input.jsonl"
    output = source if same_path else tmp_path / "output.jsonl"
    source.write_text("".join(json.dumps(doc) + "\n" for doc in documents), encoding="utf-8")
    config = Path(pack.__file__).parents[1] / "model_config" / "config_full_bf16.json"
    args = pack.build_deepseek_v41_model_args(config_path=config)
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
        "65",
        "--oversized-document-policy",
        policy,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    pack.main()
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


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
