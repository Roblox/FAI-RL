"""inference.trust_remote_code reaches every loader (Qwen4's processor and tokenizer are repo code)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core.merge as merge_module
import inference.inference as inference_module
import inference.vllm_inference as vllm_module
from core.config import InferenceConfig


class _Model:
    def merge_and_unload(self):
        return self

    def eval(self):
        return self


def _stub_vlm_lora_checkpoint(monkeypatch, tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({}))
    monkeypatch.setattr(
        inference_module, "_resolve_model_identifier", lambda _config: (str(tmp_path), True, None)
    )
    monkeypatch.setattr(inference_module, "_build_model_load_kwargs", lambda: {"device_map": "auto"})
    monkeypatch.setattr(
        merge_module.PeftConfig,
        "from_pretrained",
        lambda _path: SimpleNamespace(base_model_name_or_path="Qwen/Qwen4-35B-A3B"),
    )
    monkeypatch.setattr(merge_module, "peft_model_from_pretrained", lambda model, _path: model)

    calls = {}

    def processor_from_pretrained(name, **kwargs):
        calls["processor"] = (name, kwargs)
        return SimpleNamespace(tokenizer=SimpleNamespace(pad_token="pad", eos_token="eos"))

    def model_from_pretrained(name, **kwargs):
        calls["model"] = (name, kwargs)
        return _Model()

    monkeypatch.setattr(inference_module.AutoProcessor, "from_pretrained", processor_from_pretrained)
    monkeypatch.setattr(
        inference_module.AutoModelForImageTextToText, "from_pretrained", model_from_pretrained
    )
    return calls


def test_vlm_lora_checkpoint_loads_processor_and_base_with_remote_code(monkeypatch, tmp_path):
    calls = _stub_vlm_lora_checkpoint(monkeypatch, tmp_path)

    inference_module.load_vlm_model_and_processor(InferenceConfig(trust_remote_code=True))

    assert calls["processor"] == (str(tmp_path), {"trust_remote_code": True})
    assert calls["model"] == (
        "Qwen/Qwen4-35B-A3B",
        {"device_map": "auto", "trust_remote_code": True},
    )


def test_vlm_loads_without_remote_code_by_default(monkeypatch, tmp_path):
    calls = _stub_vlm_lora_checkpoint(monkeypatch, tmp_path)

    inference_module.load_vlm_model_and_processor(InferenceConfig())

    assert calls["processor"] == (str(tmp_path), {})
    assert calls["model"] == ("Qwen/Qwen4-35B-A3B", {"device_map": "auto"})


@pytest.mark.parametrize("is_vlm, loader", [(True, "AutoProcessor"), (False, "AutoTokenizer")])
def test_vllm_prompt_renderer_loads_with_remote_code(monkeypatch, is_vlm, loader):
    seen = {}
    monkeypatch.setattr(
        getattr(inference_module, loader),
        "from_pretrained",
        lambda name, **kwargs: seen.update(name=name, kwargs=kwargs) or object(),
    )

    inference_module._load_prompt_renderer(InferenceConfig(trust_remote_code=True), "merged", is_vlm)

    assert seen == {"name": "merged", "kwargs": {"trust_remote_code": True}}


def test_vllm_engine_runs_repo_code_only_when_asked():
    on = vllm_module.engine_kwargs("model-dir", InferenceConfig(trust_remote_code=True), 0, 1)
    off = vllm_module.engine_kwargs("model-dir", InferenceConfig(), 0, 1)

    assert on["trust_remote_code"] is True
    assert "trust_remote_code" not in off
