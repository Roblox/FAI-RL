"""Canonical PEFT LoRA / QLoRA adapter merge and CLI (``fai-rl-merge``).

``load_merged_adapter`` is the one place that loads an unquantized base model,
attaches a PEFT adapter, and merges it. Inference uses it for in-process PEFT
checkpoints, and ``merge_adapter`` (the CLI) uses it to save a standalone model
directory.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from huggingface_hub import snapshot_download
from peft import PeftConfig
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

from core.peft_lora import peft_model_from_pretrained
from utils.checkpoint_utils import TRAINING_STATE_PATTERNS
from utils.device_utils import (
    get_device_type,
    resolve_transformers_attn_implementation,
)
from utils.s3_utils import download_directory_from_s3
from utils.tokenizer_utils import prepare_tokenizer_with_model

logger = logging.getLogger(__name__)

_ADAPTER_CONFIG = "adapter_config.json"


def is_vlm_model_config(model_config: Any) -> bool:
    """Return True when *model_config* is a multimodal VLM architecture.

    Uses ``AutoModelForImageTextToText._model_mapping`` for built-in
    transformers architectures (Gemma 4, Qwen2/3-VL, etc.) and falls back to
    ``auto_map`` / ``vision_config`` for ``trust_remote_code`` models (e.g. Qwen4).
    """
    if type(model_config) in AutoModelForImageTextToText._model_mapping:
        return True
    auto_map = getattr(model_config, "auto_map", None) or {}
    return "AutoModelForImageTextToText" in auto_map or (
        getattr(model_config, "vision_config", None) is not None
    )


def is_ambiguous_model_config(model_config: Any) -> bool:
    """Return True when a base loads as both a text model and a VLM (e.g. Gemma 4).

    Training picks the auto class per algorithm, so the merge mode can't be
    inferred from the base alone; callers must pass ``is_vlm`` explicitly.
    """
    auto_map = getattr(model_config, "auto_map", None) or {}
    text_capable = type(model_config) in AutoModelForCausalLM._model_mapping or (
        "AutoModelForCausalLM" in auto_map
    )
    return text_capable and is_vlm_model_config(model_config)


def default_model_load_kwargs() -> Dict[str, Any]:
    """Unquantized ``from_pretrained`` kwargs for the merge CLI.

    Never 4-bit: QLoRA adapters merge into the bf16 base, not a quantized one.
    """
    device_type = get_device_type()
    if device_type == "mps":
        device_map: Any = {"": "mps"}
    elif device_type == "cuda":
        device_map = "auto"
    else:
        device_map = {"": "cpu"}
    kwargs: Dict[str, Any] = {"dtype": "auto", "device_map": device_map}
    attn_impl = resolve_transformers_attn_implementation(False)
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl
    return kwargs


def resolve_adapter_base(adapter_dir: str, base_model: Optional[str] = None) -> str:
    """The base model a PEFT adapter was trained on: the override, else ``adapter_config.json``."""
    name = base_model or PeftConfig.from_pretrained(adapter_dir).base_model_name_or_path
    if not name:
        raise ValueError(
            f"No base_model_name_or_path in {adapter_dir}/{_ADAPTER_CONFIG}; pass --base-model"
        )
    return name


def load_merged_adapter(
    adapter_dir: str,
    base: str,
    *,
    is_vlm: bool,
    model_load_kwargs: Dict[str, Any],
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """Load *base* unquantized, attach the adapter in *adapter_dir*, and merge it.

    *base* is a Hub id or local directory; callers download ``s3://`` bases first.
    VLMs load ``AutoModelForImageTextToText`` with the adapter directory's processor
    (falling back to the base) and never resize embeddings. Text models load
    ``AutoModelForCausalLM`` with the base tokenizer, aligned to the adapter.
    Returns ``(model, tokenizer_or_processor)`` in eval mode.
    """
    if base.startswith("s3://"):
        raise ValueError(f"load_merged_adapter needs a local or Hub base, got {base!r}")

    remote = {"trust_remote_code": True} if trust_remote_code else {}
    load_kwargs = {**model_load_kwargs, **remote}

    if is_vlm:
        try:
            tokenizer_or_processor = AutoProcessor.from_pretrained(adapter_dir, **remote)
        except Exception:
            tokenizer_or_processor = AutoProcessor.from_pretrained(base, **remote)
        model = AutoModelForImageTextToText.from_pretrained(base, **load_kwargs)
    else:
        tokenizer_or_processor = AutoTokenizer.from_pretrained(base, **remote)
        model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs)
        tokenizer_or_processor = prepare_tokenizer_with_model(
            tokenizer_or_processor, model, adapter_path=adapter_dir, logger=logger
        )

    model = peft_model_from_pretrained(model, adapter_dir).merge_and_unload()
    model.eval()
    return model, tokenizer_or_processor


def _download_s3_dir(
    uri: str, local_dir: str, region: Optional[str], endpoint_url: Optional[str] = None
) -> str:
    download_directory_from_s3(
        s3_uri=uri,
        local_dir=local_dir,
        region=region,
        endpoint_url=endpoint_url,
        exclude=TRAINING_STATE_PATTERNS,
    )
    return local_dir


def _copy_remote_code_files(base: str, output_dir: str, trust_remote_code: bool) -> None:
    """Carry a base's custom ``*.py`` files into the merged directory.

    ``auto_map`` entries point at these files, so the merged model cannot load
    with ``trust_remote_code`` without them. Hub bases are read from the
    snapshot cache, since they have no local directory to copy from.
    """
    if not trust_remote_code:
        return
    source = base if os.path.isdir(base) else snapshot_download(base, allow_patterns=["*.py"])
    for py_file in Path(source).glob("*.py"):
        shutil.copy2(py_file, Path(output_dir) / py_file.name)


def merge_adapter(
    adapter_path: str,
    output_dir: str,
    *,
    base_model: Optional[str] = None,
    trust_remote_code: bool = False,
    is_vlm: Optional[bool] = None,
    model_load_kwargs: Optional[Dict[str, Any]] = None,
    s3_region: Optional[str] = None,
    s3_endpoint_url: Optional[str] = None,
    work_dir: Optional[str] = None,
) -> None:
    """Merge a PEFT LoRA/QLoRA adapter into its base model and save locally.

    ``is_vlm=None`` detects a VLM from the base model config.
    """
    abs_output = os.path.abspath(output_dir)
    if not adapter_path.startswith("s3://") and abs_output == os.path.abspath(adapter_path):
        raise ValueError(f"output_dir must not be the adapter directory itself: {output_dir}")
    if os.path.exists(os.path.join(abs_output, _ADAPTER_CONFIG)):
        raise ValueError(
            f"output_dir already contains {_ADAPTER_CONFIG}; choose an empty directory: {output_dir}"
        )

    remote = {"trust_remote_code": True} if trust_remote_code else {}
    with tempfile.TemporaryDirectory(prefix="fai_rl_merge_", dir=work_dir) as work:
        if adapter_path.startswith("s3://"):
            adapter_dir = _download_s3_dir(
                adapter_path, os.path.join(work, "adapter"), s3_region, s3_endpoint_url
            )
        else:
            adapter_dir = os.path.abspath(adapter_path)
        if not os.path.exists(os.path.join(adapter_dir, _ADAPTER_CONFIG)):
            raise FileNotFoundError(f"{_ADAPTER_CONFIG} not found in adapter path: {adapter_path}")

        base_name = resolve_adapter_base(adapter_dir, base_model)
        base_dir = (
            _download_s3_dir(base_name, os.path.join(work, "base"), s3_region, s3_endpoint_url)
            if base_name.startswith("s3://")
            else base_name
        )

        if is_vlm is None:
            base_config = AutoConfig.from_pretrained(base_dir, **remote)
            if is_ambiguous_model_config(base_config):
                raise ValueError(
                    f"Base {base_name} loads as both a text model and a VLM; "
                    "pass --text or --vlm to match the training algorithm"
                )
            use_vlm = is_vlm_model_config(base_config)
        else:
            use_vlm = is_vlm
        model, tokenizer_or_processor = load_merged_adapter(
            adapter_dir,
            base_dir,
            is_vlm=use_vlm,
            model_load_kwargs=(
                default_model_load_kwargs() if model_load_kwargs is None else model_load_kwargs
            ),
            trust_remote_code=trust_remote_code,
        )

        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer_or_processor.save_pretrained(output_dir)
        _copy_remote_code_files(base_dir, output_dir, trust_remote_code)
        del model, tokenizer_or_processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(
        "Merged %s into %s (base=%s, is_vlm=%s)", adapter_path, output_dir, base_name, use_vlm
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fai-rl-merge",
        description="Merge a PEFT LoRA/QLoRA adapter into its base model.",
    )
    parser.add_argument(
        "--adapter",
        required=True,
        help="Path or s3:// URI to the PEFT adapter checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination local directory for the merged model.",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Optional override for base_model_name_or_path (Hub ID, local path, or s3:// URI).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--vlm",
        dest="is_vlm",
        action="store_true",
        default=None,
        help="Merge as a VLM (AutoModelForImageTextToText). Default: detect from the base config "
        "when it is VLM-only; required for bases that load as both.",
    )
    mode.add_argument(
        "--text",
        dest="is_vlm",
        action="store_false",
        help="Merge as a text model (AutoModelForCausalLM), matching a text-trained adapter.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading the base model and tokenizer/processor.",
    )
    parser.add_argument(
        "--s3-region",
        default=None,
        help="Optional AWS region override for S3 downloads.",
    )
    parser.add_argument(
        "--s3-endpoint-url",
        default=None,
        help="Optional custom S3-compatible endpoint URL for S3 downloads.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    merge_adapter(
        adapter_path=args.adapter,
        output_dir=args.output,
        base_model=args.base_model,
        trust_remote_code=args.trust_remote_code,
        is_vlm=args.is_vlm,
        s3_region=args.s3_region,
        s3_endpoint_url=args.s3_endpoint_url,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
