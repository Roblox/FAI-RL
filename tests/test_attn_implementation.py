import importlib.metadata

import pytest
import torch

from core.config import ModelConfig
from utils import device_utils
from utils.device_utils import resolve_transformers_attn_implementation


@pytest.fixture
def gpu(monkeypatch):
    """Pretend a CUDA GPU of the given compute capability, with flash-attn 2 installed."""

    def set_gpu(major, fa3_installed=True, fa4_installed=True):
        monkeypatch.setattr(device_utils, "is_cuda_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (major, 0))
        monkeypatch.setattr(device_utils, "flash_attn_installed", lambda: True)
        monkeypatch.setattr(device_utils, "flash_attn_3_installed", lambda: fa3_installed)
        monkeypatch.setattr(device_utils, "flash_attn_4_installed", lambda: fa4_installed)

    return set_gpu


def test_version_4_uses_flash_attention_4_on_blackwell(gpu):
    gpu(10)
    assert resolve_transformers_attn_implementation(True, 4) == "flash_attention_4"


def test_version_4_falls_back_to_flash_attention_2_on_hopper(gpu):
    gpu(9)
    assert resolve_transformers_attn_implementation(True, 4) == "flash_attention_2"


def test_version_4_falls_back_to_flash_attention_2_before_blackwell(gpu):
    gpu(8)
    assert resolve_transformers_attn_implementation(True, 4) == "flash_attention_2"


def test_version_4_falls_back_to_flash_attention_2_without_the_package(gpu):
    gpu(10, fa4_installed=False)
    assert resolve_transformers_attn_implementation(True, 4) == "flash_attention_2"


def test_version_3_uses_flash_attention_3_on_hopper(gpu):
    gpu(9)
    assert resolve_transformers_attn_implementation(True, 3) == "flash_attention_3"


def test_version_3_falls_back_to_flash_attention_2_on_blackwell(gpu):
    gpu(10)
    assert resolve_transformers_attn_implementation(True, 3) == "flash_attention_2"


def test_version_3_falls_back_to_flash_attention_2_without_the_package(gpu):
    gpu(9, fa3_installed=False)
    assert resolve_transformers_attn_implementation(True, 3) == "flash_attention_2"


def test_default_version_keeps_flash_attention_2(gpu):
    gpu(10)
    assert resolve_transformers_attn_implementation(True) == "flash_attention_2"


def test_version_4_without_use_flash_attention_stays_on_sdpa(gpu):
    gpu(10)
    assert resolve_transformers_attn_implementation(False, 4) == "sdpa"


def test_unknown_version_is_rejected(gpu):
    gpu(10)
    with pytest.raises(ValueError, match="flash_attention_version"):
        resolve_transformers_attn_implementation(True, 5)


def test_flash_attn_4_detection_ignores_the_flash_attn_2_bundled_cute(monkeypatch):
    def version(name):
        if name == "flash-attn-4":
            raise importlib.metadata.PackageNotFoundError(name)
        return "2.8.3.post2"

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert device_utils.flash_attn_4_installed() is False


def test_model_config_defaults_to_flash_attention_2_and_round_trips():
    cfg = ModelConfig(base_model_name="Qwen/Qwen3-8B")
    assert cfg.flash_attention_version == 2
    cfg = ModelConfig(base_model_name="Qwen/Qwen3-8B", flash_attention_version=4)
    assert cfg.to_dict()["flash_attention_version"] == 4
