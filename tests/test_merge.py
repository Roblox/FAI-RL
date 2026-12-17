"""Tests for canonical PEFT LoRA/QLoRA merge (core.merge / fai-rl-merge)."""

import json
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Gemma4Config,
    GPT2Config,
    Qwen2VLConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core.merge as merge_mod
from core.merge import is_ambiguous_model_config, is_vlm_model_config, merge_adapter
from tests.conftest import make_tiny_lm
from utils.checkpoint_utils import TRAINING_STATE_PATTERNS


class _FakeModel:
    def merge_and_unload(self):
        return self

    def eval(self):
        return self

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "config.json").write_text("{}")


class _FakeTokenizer:
    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


def _write_adapter(path: Path, base: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": base})
    )


@pytest.fixture
def fake_loaders(monkeypatch):
    """Replace model/tokenizer/S3 I/O in core.merge; returns the call log."""
    calls = {"downloads": [], "tokenizer_calls": []}

    def fake_download(s3_uri, local_dir, **kwargs):
        calls["downloads"].append((s3_uri, kwargs.get("exclude"), kwargs.get("endpoint_url")))
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        if s3_uri.endswith("/checkpoint-10"):
            _write_adapter(Path(local_dir), "s3://bucket/prev-run/checkpoint-50")
        else:
            (Path(local_dir) / "config.json").write_text(json.dumps({"model_type": "gpt2"}))

    monkeypatch.setattr(merge_mod, "download_directory_from_s3", fake_download)
    monkeypatch.setattr(merge_mod.AutoConfig, "from_pretrained", lambda *_a, **_k: GPT2Config())
    monkeypatch.setattr(
        merge_mod.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: _FakeModel()
    )
    monkeypatch.setattr(
        merge_mod.AutoTokenizer,
        "from_pretrained",
        lambda *_a, **_k: calls["tokenizer_calls"].append(_k) or _FakeTokenizer(),
    )
    monkeypatch.setattr(merge_mod, "prepare_tokenizer_with_model", lambda tok, *_a, **_k: tok)
    monkeypatch.setattr(merge_mod, "peft_model_from_pretrained", lambda model, *_a, **_k: model)
    return calls


def test_is_vlm_model_config_detects_multimodal_bases():
    assert is_vlm_model_config(Gemma4Config()) is True
    assert is_vlm_model_config(Qwen2VLConfig()) is True
    assert is_vlm_model_config(GPT2Config()) is False

    class _RemoteByVision:
        vision_config = {"hidden_size": 64}

    class _RemoteByAutoMap:
        auto_map = {"AutoModelForImageTextToText": "modeling_qwen4.Qwen4ForConditionalGeneration"}

    assert is_vlm_model_config(_RemoteByVision()) is True
    assert is_vlm_model_config(_RemoteByAutoMap()) is True


def test_is_ambiguous_model_config_only_for_text_and_vlm_capable_bases():
    assert is_ambiguous_model_config(Gemma4Config()) is True
    assert is_ambiguous_model_config(Qwen2VLConfig()) is False
    assert is_ambiguous_model_config(GPT2Config()) is False


def test_ambiguous_base_requires_explicit_mode(fake_loaders, monkeypatch):
    monkeypatch.setattr(merge_mod.AutoConfig, "from_pretrained", lambda *_a, **_k: Gemma4Config())
    with pytest.raises(ValueError, match="--text or --vlm"):
        merge_adapter(adapter_path="s3://bucket/run/checkpoint-10", output_dir="/unused")


@pytest.mark.parametrize("config_cls", [Qwen2VLConfig, GPT2Config])
def test_unambiguous_base_auto_detects_mode(fake_loaders, monkeypatch, tmp_path, config_cls):
    modes = []
    monkeypatch.setattr(merge_mod.AutoConfig, "from_pretrained", lambda *_a, **_k: config_cls())
    monkeypatch.setattr(
        merge_mod,
        "load_merged_adapter",
        lambda *_a, is_vlm, **_k: modes.append(is_vlm) or (_FakeModel(), _FakeTokenizer()),
    )
    merge_adapter(adapter_path="s3://bucket/run/checkpoint-10", output_dir=str(tmp_path / "out"))
    assert modes == [config_cls is Qwen2VLConfig]


def test_explicit_mode_skips_ambiguity_check(fake_loaders, monkeypatch, tmp_path):
    modes = []
    monkeypatch.setattr(
        merge_mod,
        "load_merged_adapter",
        lambda *_a, is_vlm, **_k: modes.append(is_vlm) or (_FakeModel(), _FakeTokenizer()),
    )
    merge_adapter(
        adapter_path="s3://bucket/run/checkpoint-10",
        output_dir=str(tmp_path / "out"),
        is_vlm=False,
    )
    assert modes == [False]


def test_default_model_load_kwargs_uses_auto_dtype_not_deprecated_torch_dtype():
    kwargs = merge_mod.default_model_load_kwargs()

    assert kwargs["dtype"] == "auto"
    assert "torch_dtype" not in kwargs
    assert "device_map" in kwargs


def test_merge_adapter_local_text_lora_end_to_end(monkeypatch, tmp_path):
    """Real GPT-2 + LoRA adapter -> merge_adapter -> standalone HF model with matching logits."""
    monkeypatch.setattr(
        merge_mod,
        "default_model_load_kwargs",
        lambda: {"dtype": torch.float32, "device_map": {"": "cpu"}},
    )
    base_model, tokenizer = make_tiny_lm(seed=42)
    base_dir = tmp_path / "base"
    base_model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)

    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], task_type="CAUSAL_LM")
    peft_model = get_peft_model(base_model, lora_cfg)
    for name, param in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(param, 0.05)

    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(adapter_dir)
    cfg_path = adapter_dir / "adapter_config.json"
    cfg_data = json.loads(cfg_path.read_text())
    cfg_data["base_model_name_or_path"] = str(base_dir)
    cfg_path.write_text(json.dumps(cfg_data))

    inputs = tokenizer("Game A has score 10.", return_tensors="pt")
    peft_model.eval()
    with torch.no_grad():
        expected_logits = peft_model(**inputs).logits

    output_dir = tmp_path / "merged"
    merge_adapter(
        adapter_path=str(adapter_dir),
        output_dir=str(output_dir),
    )

    assert (output_dir / "config.json").exists()
    assert not (output_dir / "adapter_config.json").exists()

    reloaded = AutoModelForCausalLM.from_pretrained(output_dir, dtype=torch.float32)
    reloaded_tok = AutoTokenizer.from_pretrained(output_dir)
    assert reloaded_tok.chat_template == tokenizer.chat_template
    reloaded.eval()
    with torch.no_grad():
        merged_logits = reloaded(**inputs).logits
    assert torch.allclose(merged_logits, expected_logits, atol=1e-4)


def test_merge_adapter_resolves_s3_adapter_and_s3_base(fake_loaders, tmp_path):
    output_dir = tmp_path / "merged"
    merge_adapter(
        adapter_path="s3://bucket/run/checkpoint-10",
        output_dir=str(output_dir),
        s3_endpoint_url="https://minio.local",
    )

    assert fake_loaders["downloads"] == [
        ("s3://bucket/run/checkpoint-10", TRAINING_STATE_PATTERNS, "https://minio.local"),
        ("s3://bucket/prev-run/checkpoint-50", TRAINING_STATE_PATTERNS, "https://minio.local"),
    ]
    assert (output_dir / "config.json").exists()


def test_tokenizer_errors_propagate_without_silently_trusting_remote_code(monkeypatch):
    attempts = []

    def failing_tokenizer(name, **kwargs):
        attempts.append(kwargs)
        raise OSError("network down")

    monkeypatch.setattr(merge_mod.AutoTokenizer, "from_pretrained", failing_tokenizer)

    with pytest.raises(OSError, match="network down"):
        merge_mod.load_merged_adapter(
            "unused-adapter", "Some/Hub-Model", is_vlm=False, model_load_kwargs={}
        )

    assert attempts == [{}]


def test_remote_code_files_come_from_the_hub_snapshot_only_when_trusted(monkeypatch, tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "modeling_qwen4.py").write_text("# repo code")
    requested = []

    def fake_snapshot_download(repo_id, allow_patterns):
        requested.append((repo_id, allow_patterns))
        return str(snapshot)

    monkeypatch.setattr(merge_mod, "snapshot_download", fake_snapshot_download)

    untrusted_out = tmp_path / "untrusted"
    untrusted_out.mkdir()
    merge_mod._copy_remote_code_files("Qwen/Qwen4-35B-A3B", str(untrusted_out), False)
    assert requested == []
    assert not (untrusted_out / "modeling_qwen4.py").exists()

    trusted_out = tmp_path / "trusted"
    trusted_out.mkdir()
    merge_mod._copy_remote_code_files("Qwen/Qwen4-35B-A3B", str(trusted_out), True)
    assert requested == [("Qwen/Qwen4-35B-A3B", ["*.py"])]
    assert (trusted_out / "modeling_qwen4.py").read_text() == "# repo code"

    local_untrusted = tmp_path / "local_untrusted"
    local_untrusted.mkdir()
    merge_mod._copy_remote_code_files(str(snapshot), str(local_untrusted), False)
    assert not (local_untrusted / "modeling_qwen4.py").exists()

    local_trusted = tmp_path / "local_trusted"
    local_trusted.mkdir()
    merge_mod._copy_remote_code_files(str(snapshot), str(local_trusted), True)
    assert (local_trusted / "modeling_qwen4.py").read_text() == "# repo code"


def test_cli_main_forwards_arguments(monkeypatch):
    captured = {}

    def fake_merge(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(merge_mod, "merge_adapter", fake_merge)
    rc = merge_mod.main(
        [
            "--adapter",
            "s3://b/run/checkpoint-10",
            "--output",
            "/tmp/merged",
            "--trust-remote-code",
            "--s3-endpoint-url",
            "https://minio.local",
        ]
    )
    assert rc == 0
    assert captured["adapter_path"] == "s3://b/run/checkpoint-10"
    assert captured["output_dir"] == "/tmp/merged"
    assert captured["trust_remote_code"] is True
    assert captured["is_vlm"] is None
    assert captured["s3_endpoint_url"] == "https://minio.local"


@pytest.mark.parametrize(("flag", "expected"), [("--vlm", True), ("--text", False)])
def test_cli_mode_flags_set_is_vlm(monkeypatch, flag, expected):
    captured = {}
    monkeypatch.setattr(merge_mod, "merge_adapter", lambda **kw: captured.update(kw))
    merge_mod.main(["--adapter", "/a", "--output", "/o", flag])
    assert captured["is_vlm"] is expected


def test_cli_rejects_vlm_and_text_together():
    with pytest.raises(SystemExit):
        merge_mod.parse_args(["--adapter", "/a", "--output", "/o", "--vlm", "--text"])


def test_merge_adapter_rejects_output_dir_matching_or_containing_adapter(tmp_path):
    adapter_dir = tmp_path / "adapter"
    _write_adapter(adapter_dir, "gpt2")

    with pytest.raises(ValueError, match="adapter directory itself"):
        merge_adapter(adapter_path=str(adapter_dir), output_dir=str(adapter_dir))

    existing_adapter_out = tmp_path / "existing"
    _write_adapter(existing_adapter_out, "gpt2")
    with pytest.raises(ValueError, match="already contains adapter_config.json"):
        merge_adapter(adapter_path=str(adapter_dir), output_dir=str(existing_adapter_out))


def test_merge_adapter_uses_caller_work_dir_for_temp_downloads(fake_loaders, monkeypatch, tmp_path):
    work_root = tmp_path / "custom_work"
    work_root.mkdir()
    download_dirs = []
    orig_download = merge_mod.download_directory_from_s3

    def recording_download(s3_uri, local_dir, **kwargs):
        download_dirs.append(Path(local_dir))
        return orig_download(s3_uri, local_dir, **kwargs)

    monkeypatch.setattr(merge_mod, "download_directory_from_s3", recording_download)
    merge_adapter(
        adapter_path="s3://bucket/run/checkpoint-10",
        output_dir=str(tmp_path / "merged"),
        work_dir=str(work_root),
    )

    assert len(download_dirs) == 2
    assert all(work_root in d.parents for d in download_dirs)
