from __future__ import annotations

import os, sys
import logging
import re
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, TYPE_CHECKING, Iterable

# Workaround for a bug in transformers where build_peft_weight_mapping passes
# distributed_operation/quantization_operation as constructor kwargs to
# WeightConverter, but WeightConverter.__init__ only accepts source_patterns,
# target_patterns, and operations. This is triggered when loading a PEFT
# checkpoint for a MoE model (e.g. Qwen3-30B-A3B).
def _patch_weight_converter_init():
    try:
        from transformers.core_model_loading import WeightConverter
        if getattr(WeightConverter, "_fai_rl_patched", False):
            return
        _orig_init = WeightConverter.__init__

        def _patched_init(self, source_patterns, target_patterns, operations, **kwargs):
            _orig_init(self, source_patterns, target_patterns, operations)
            for k, v in kwargs.items():
                try:
                    setattr(self, k, v)
                except (AttributeError, TypeError):
                    pass

        WeightConverter.__init__ = _patched_init
        WeightConverter._fai_rl_patched = True
    except (ImportError, AttributeError):
        pass

_patch_weight_converter_init()


# Workaround for two bugs in PEFT 0.19.0 when using TRL 1.2+ DPO with MoE LoRA:
#
# Fix 1 — single-adapter restriction: PEFT 0.19.0 raises ValueError if any two
# LoRA adapters on the same model both use target_parameters. TRL 1.2 adds a
# second adapter ("ref") for reference logprob computation, triggering this
# check. We bypass it by temporarily hiding other adapters' target_parameters
# during _create_and_replace (which is called for every regular LoRA layer).
#
# Fix 2 — silent skip of existing ParamWrapper: _inject_parameters iterates
# named_modules to find parameters to wrap. After the first adapter creates
# ParamWrapper at "...experts.0.gate_up_proj", the second adapter's iteration
# finds ParamWrapper and calls named_parameters(recurse=False) on it, yielding
# ("base_layer", param). The key built is "...experts.0.gate_up_proj.base_layer",
# which doesn't match target_names={"gate_up_proj"} via endswith, so the second
# adapter is silently never injected into any MoE layer. We post-process
# inject_adapter to find ParamWrapper modules that are still missing the new
# adapter and call update_layer directly.
def _patch_peft_moe_multi_adapter():
    try:
        from peft.tuners.lora.model import LoraModel
        if getattr(LoraModel, "_fai_rl_multi_adapter_patched", False):
            return

        _orig_car = LoraModel._create_and_replace

        def _patched_car(self, lora_config, adapter_name, *args, **kwargs):
            saved = {}
            if getattr(lora_config, "target_parameters", None):
                for k, conf in self.peft_config.items():
                    if k != adapter_name and getattr(conf, "target_parameters", None):
                        saved[k] = conf.target_parameters
                        conf.target_parameters = None
            try:
                return _orig_car(self, lora_config, adapter_name, *args, **kwargs)
            finally:
                for k, v in saved.items():
                    self.peft_config[k].target_parameters = v

        LoraModel._create_and_replace = _patched_car

        _orig_inject = LoraModel.inject_adapter

        def _patched_inject(self, model, adapter_name, *args, **kwargs):
            _orig_inject(self, model, adapter_name, *args, **kwargs)
            try:
                from peft.tuners.lora.layer import ParamWrapper
                from peft.utils.other import get_pattern_key
                peft_cfg = self.peft_config.get(adapter_name)
                if peft_cfg is None or not getattr(peft_cfg, "target_parameters", None):
                    return
                target_params = set(peft_cfg.target_parameters)
                is_active = adapter_name in (getattr(self, "active_adapters", None) or [])
                for module_path, module in model.named_modules():
                    if not isinstance(module, ParamWrapper):
                        continue
                    if adapter_name in module.lora_A:
                        continue
                    param_name = getattr(module, "parameter_name", None)
                    if param_name is None:
                        continue
                    if not any(param_name == t or module_path.endswith(f".{t}") for t in target_params):
                        continue
                    # Infer r from existing adapter weights rather than from peft_cfg.r,
                    # because the checkpoint may have been trained with a different r than
                    # what the current recipe specifies. For 3D MoE parameters,
                    # lora_A.weight.shape[0] == r * num_experts, so we back-calculate r.
                    existing = [k for k in module.lora_A if k != adapter_name]
                    if existing:
                        r_times_n = module.lora_A[existing[0]].weight.shape[0]
                        r = r_times_n // max(1, module.num_experts)
                        alpha = module.lora_alpha.get(existing[0], r)
                    else:
                        r_key = get_pattern_key(peft_cfg.rank_pattern.keys(), module_path)
                        alpha_key = get_pattern_key(peft_cfg.alpha_pattern.keys(), module_path)
                        r = peft_cfg.rank_pattern.get(r_key, peft_cfg.r)
                        alpha = peft_cfg.alpha_pattern.get(alpha_key, peft_cfg.lora_alpha)
                    module.update_layer(adapter_name, r, lora_alpha=alpha, config=peft_cfg)
                    if not is_active:
                        module.lora_A[adapter_name].requires_grad_(False)
                        module.lora_B[adapter_name].requires_grad_(False)
            except (ImportError, AttributeError):
                pass

        LoraModel.inject_adapter = _patched_inject
        LoraModel._fai_rl_multi_adapter_patched = True
    except (ImportError, AttributeError):
        pass

_patch_peft_moe_multi_adapter()

if TYPE_CHECKING:
    from transformers import BitsAndBytesConfig
import wandb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

from .config import ExperimentConfig
from .peft_lora import peft_model_from_pretrained, register_clippable_linear_lora

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.logging_utils import setup_logging, SafeLogger
from utils.checkpoint_utils import TRAINING_STATE_PATTERNS
from utils.s3_utils import build_s3_callback, download_directory_from_s3
from utils.tokenizer_utils import prepare_tokenizer_with_model
from utils.device_utils import (
    get_device_type,
    is_cuda_available,
    is_mps_available,
    supports_quantization,
    adapt_config_for_device,
    log_device_info,
    resolve_transformers_attn_implementation,
)


class BaseTrainer(ABC):
    """Abstract base class for all trainers."""

    _VISION_ENCODER_ATTRS = ("visual", "vision_tower", "vision_model")
    _AUDIO_ENCODER_ATTRS = ("audio_tower", "audio_model", "audio_encoder")
    # Gemma 4 keeps modality-to-language projection blocks outside each tower.
    # They are also skipped entirely when that modality is absent.
    _VISION_UNUSED_ATTRS = _VISION_ENCODER_ATTRS + ("embed_vision",)
    _AUDIO_UNUSED_ATTRS = _AUDIO_ENCODER_ATTRS + ("embed_audio",)

    # Auto class used to load the base model. Text trainers use
    # AutoModelForCausalLM (the default); the multimodal trainer overrides this
    # with AutoModelForImageTextToText so the same loading/PEFT-resume logic in
    # load_base_model_for_training works unchanged for vision-language models.
    _auto_model_class = AutoModelForCausalLM

    def __init__(self, config: ExperimentConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        # Use provided logger or create a new one
        # Wrap logger with SafeLogger to prevent logging errors from crashing training
        # Uses RobustFileHandler internally for handling stale file handles
        if logger is not None:
            self.logger = SafeLogger(logger)
        else:
            base_logger = setup_logging(self.__class__.__name__)
            self.logger = SafeLogger(base_logger)
        
        # Detect device type and adapt configuration for platform compatibility
        self.device_type = get_device_type()
        self.logger.info(f"Detected device type: {self.device_type.upper()}")
        
        # Adapt config for the current device (handles MPS/CPU limitations)
        self.config = adapt_config_for_device(self.config)

        self.local_rank = int(os.environ.get("LOCAL_RANK", -1))
        self.is_main_process = self.local_rank == -1 or self.local_rank == 0

        # Strong reference to the ZeRO-3 HfDeepSpeedConfig (set lazily before model
        # load). Transformers keeps only a weakref, so this must outlive
        # from_pretrained to keep parameter partitioning active. See
        # _maybe_enable_deepspeed_zero3_init.
        self._hf_deepspeed_config = None

        # Download model from S3 if base_model_name is an s3:// URI. This must
        # happen before setup_model() so all trainers transparently get a local
        # path. Rank 0 (per-node) downloads; other ranks wait on a sentinel file.
        self._maybe_download_s3_model()

        # For HuggingFace Hub models, pre-download on rank 0 before the other
        # ranks call from_pretrained, so concurrent cold-cache Hub resolves don't
        # race (which returns None for files like preprocessor_config.json and
        # crashes non-zero ranks). No-op single-process / local dir / s3 path.
        self._warm_hub_cache_rank0_first()

        # Set device for distributed training
        if self.local_rank != -1:
            if is_cuda_available():
                torch.cuda.set_device(self.local_rank)
                self.logger.info(f"Set CUDA device to GPU {self.local_rank} for this process")
            elif is_mps_available():
                # MPS doesn't support multi-device, but we handle it gracefully
                self.logger.info("MPS detected - running in single-device mode")
        
        # Log device information on main process
        if self.is_main_process:
            log_device_info()

        # Initialize wandb if enabled and on main process
        if self.is_main_process and self.config.wandb.enabled:
            self.setup_wandb()

        # Set memory optimization for CUDA
        if is_cuda_available():
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        # Populated by apply_eval_holdout when training.eval_enabled is on.
        self.eval_dataset = None

    # Supervised trainers (SFT/CPT/DPO/sft_vlm) can hold out eval loss.
    # GRPO/GSPO override this: eval would generate completions.
    supports_early_stopping = True

    def apply_eval_holdout(self, dataset):
        """Hold out an eval split when evaluation is enabled.

        Returns ``(train_dataset, eval_dataset_or_None)``. Call this after the
        trainer has mapped/filtered rows so eval uses the same features as train.
        """
        t = self.config.training
        if not getattr(t, "eval_enabled", t.early_stopping):
            return dataset, None
        if not self.supports_early_stopping:
            self.logger.warning(
                "evaluation is not supported for this algorithm; ignoring"
            )
            return dataset, None
        from utils.early_stopping import hold_out_eval_dataset

        train_ds, eval_ds = hold_out_eval_dataset(
            dataset, t.eval_split_ratio, logger=self.logger
        )
        self.eval_dataset = eval_ds
        return train_ds, eval_ds

    def early_stopping_training_kwargs(self, base_kwargs=None) -> dict:
        """Extra TRL/HF TrainingArguments fields for evaluation."""
        t = self.config.training
        if (
            not getattr(t, "eval_enabled", t.early_stopping)
            or not self.supports_early_stopping
        ):
            return {}
        from utils.early_stopping import training_args_for_early_stopping

        return training_args_for_early_stopping(
            t, base_kwargs=base_kwargs, logger=self.logger
        )

    def training_args_with_early_stopping(self, **kwargs) -> dict:
        """Recipe training-arg kwargs with evaluation overrides applied.

        Evaluation owns eval_strategy and early stopping additionally owns the
        save strategy, so trainers must merge these overrides before building
        their TRL config.
        """
        kwargs.update(self.early_stopping_training_kwargs(base_kwargs=kwargs))
        return kwargs

    def trainer_eval_kwargs(self) -> dict:
        """``eval_dataset=...`` for the TRL trainer constructor, if held out."""
        if getattr(self, "eval_dataset", None) is None:
            return {}
        return {"eval_dataset": self.eval_dataset}

    def _maybe_download_s3_model(self) -> None:
        """Download the base model from S3 if base_model_name is an s3:// URI.

        On each node, local rank 0 performs the download into a deterministic
        cache directory under the system temp dir.  Other local ranks busy-wait
        on a sentinel file written by rank 0 once the download completes.
        Subsequent runs on the same node reuse the cached directory, so the
        download only happens once per node per unique S3 URI.

        After this method returns, self.config.model.base_model_name points to
        a local directory. Full HF checkpoints load from that path directly.
        PEFT/LoRA adapter dirs are detected later by load_base_model_for_training.
        """
        import hashlib
        import tempfile
        import time

        model_name = self.config.model.base_model_name
        if not model_name.startswith("s3://"):
            return

        uri_hash = hashlib.md5(model_name.encode()).hexdigest()[:12]
        cache_dir = os.path.join(tempfile.gettempdir(), f"fai-rl-model-{uri_hash}")
        sentinel = os.path.join(cache_dir, ".download_complete")

        region = getattr(self.config.model, "s3_region", None)
        endpoint_url = getattr(self.config.model, "s3_endpoint_url", None)

        if self.local_rank <= 0:
            # local_rank=-1 (single GPU) or local_rank=0 (first GPU per node)
            if not os.path.exists(sentinel):
                self.logger.info("Downloading model from %s -> %s", model_name, cache_dir)
                download_directory_from_s3(
                    model_name,
                    cache_dir,
                    region=region,
                    endpoint_url=endpoint_url,
                    exclude=TRAINING_STATE_PATTERNS,
                )
                open(sentinel, "w").close()
                self.logger.info("Model download complete, cached at %s", cache_dir)
            else:
                self.logger.info("Reusing cached model at %s", cache_dir)
        else:
            # Non-zero local ranks wait for rank 0 to finish downloading.
            self.logger.info(
                "Local rank %d waiting for model download by rank 0...", self.local_rank
            )
            timeout = 3600
            elapsed = 0
            while not os.path.exists(sentinel):
                time.sleep(5)
                elapsed += 5
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"Timed out after {timeout}s waiting for S3 model download at {cache_dir}"
                    )

        self.config.model.base_model_name = cache_dir

    def _warm_hub_cache_rank0_first(self) -> None:
        """Pre-download a HuggingFace Hub model on local rank 0 before peers load it.

        Multi-rank jobs (torchrun/deepspeed/Ray Train) call from_pretrained on
        every rank at once. On a cold cache those concurrent Hub resolves race /
        get throttled and can return None for a file like preprocessor_config.json,
        crashing the losing ranks with "Can't load image processor ...". Here
        local rank 0 downloads the full snapshot and checks that every file the
        Hub lists is on disk before it releases peers via a sentinel file, so
        their from_pretrained calls resolve against a complete cache.

        The check matters because snapshot_download returns an existing snapshot
        folder without verifying it whenever its own repo listing call fails
        (timeout, 429, 5xx). Peers then die with "does not appear to have a file
        named model-000NN-of-000MM.safetensors".

        The sentinel is keyed on the launch's rendezvous env, so one left in the
        temp dir by an earlier run can't release peers before this run's rank 0
        has verified the cache.

        No-op for single-process runs (local_rank == -1) and for local *full*
        model directories. A local PEFT adapter dir still needs the Hub base
        (adapter_config.base_model_name_or_path) warmed, because that is what
        from_pretrained / AutoProcessor load next.
        """
        model_name = self._hub_model_id_for_cache_warm()
        if model_name is None:
            return

        import time

        sentinel_dir = self._hub_warm_sentinel_dir(model_name)
        sentinel = os.path.join(sentinel_dir, ".download_complete")

        if self.local_rank == 0:
            self.logger.info("Warming HF cache for %s on rank 0...", model_name)
            self._download_complete_hub_snapshot(model_name)
            os.makedirs(sentinel_dir, exist_ok=True)
            open(sentinel, "w").close()
            self.logger.info("HF cache warm; released peer ranks.")
        else:
            self.logger.info(
                "Local rank %d waiting for HF cache warm by rank 0...", self.local_rank
            )
            timeout = 3600
            elapsed = 0
            while not os.path.exists(sentinel):
                time.sleep(5)
                elapsed += 5
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"Timed out after {timeout}s waiting for HF cache warm at {sentinel_dir}"
                    )

        # huggingface_hub and transformers read these once at import, so this
        # process's from_pretrained calls still reach the Hub and rely on the
        # verified cache above. Only child processes and libraries that read
        # the env at call time (e.g. vLLM) are switched to offline.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    @staticmethod
    def _hub_warm_sentinel_dir(model_name: str) -> str:
        """Per-launch temp dir whose sentinel file marks the Hub cache as warm."""
        import hashlib
        import tempfile

        launch = ":".join(
            os.environ.get(key, "")
            for key in ("MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID")
        )
        key_hash = hashlib.md5(f"{model_name}|{launch}".encode()).hexdigest()[:12]
        return os.path.join(tempfile.gettempdir(), f"fai-rl-hub-{key_hash}")

    def _download_complete_hub_snapshot(self, model_name: str, attempts: int = 3) -> str:
        """snapshot_download model_name, retrying until every file the Hub lists is on disk."""
        import time
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

        for attempt in range(1, attempts + 1):
            error: Optional[Exception] = None
            try:
                info = HfApi().model_info(model_name)
                snapshot_dir = snapshot_download(model_name)
            except (RepositoryNotFoundError, RevisionNotFoundError):
                raise
            except Exception as e:
                error = e
                problem = f"{type(e).__name__}: {e}"
            else:
                missing = [
                    sibling.rfilename
                    for sibling in info.siblings or []
                    if not os.path.exists(os.path.join(snapshot_dir, sibling.rfilename))
                ]
                if not missing:
                    return snapshot_dir
                problem = f"{snapshot_dir} is missing {len(missing)} file(s), e.g. {missing[:3]}"

            if attempt == attempts:
                raise RuntimeError(
                    f"Could not download a complete snapshot of {model_name} "
                    f"after {attempts} attempts: {problem}"
                ) from error
            delay = 15 * attempt
            self.logger.warning(
                "HF snapshot of %s incomplete (%s); retrying in %ds (attempt %d/%d)",
                model_name, problem, delay, attempt + 1, attempts,
            )
            time.sleep(delay)

    def _hub_model_id_for_cache_warm(self) -> Optional[str]:
        """Hub id that peer ranks will from_pretrained, or None if no Hub warm is needed."""
        if self.local_rank == -1:
            return None

        model_name = self.config.model.base_model_name
        if not os.path.isdir(model_name):
            return model_name

        adapter_config_path = os.path.join(model_name, "adapter_config.json")
        if not os.path.exists(adapter_config_path):
            return None

        from peft import PeftConfig

        hub_id = PeftConfig.from_pretrained(model_name).base_model_name_or_path
        if not hub_id or os.path.isdir(hub_id):
            return None
        return hub_id

    def setup_wandb(self):
        """Initialize Weights & Biases logging."""
        # Export API key and base URL to env so HF Trainer subprocesses / TRL
        # integrations also pick them up. Recipe values take precedence over
        # existing env vars so configs are reproducible.
        api_key = getattr(self.config.wandb, "api_key", None)
        base_url = getattr(self.config.wandb, "base_url", None)
        if base_url:
            os.environ["WANDB_BASE_URL"] = base_url
        if api_key:
            os.environ["WANDB_API_KEY"] = api_key
            try:
                login_kwargs = {"key": api_key}
                if base_url:
                    login_kwargs["host"] = base_url
                wandb.login(**login_kwargs)
            except Exception as e:
                self.logger.warning(f"wandb.login failed, will rely on env var: {e}")
        elif not os.environ.get("WANDB_API_KEY"):
            self.logger.warning(
                "wandb.enabled=true but no api_key in recipe and no WANDB_API_KEY env var set; "
                "wandb.init may fail or fall back to anonymous mode."
            )

        wandb.init(
            project=self.config.wandb.project,
            entity=self.config.wandb.entity,
            name=self.config.wandb.name,
            tags=self.config.wandb.tags,
            config={
                **self.config.model.to_dict(),
                **self.config.data.to_dict(),
                **self.config.training.to_dict(),
            }
        )
        self.logger.info("Wandb initialized")

    def cleanup_wandb(self):
        """Clean up wandb session."""
        if self.is_main_process and self.config.wandb.enabled:
            wandb.finish()
            self.logger.info("Wandb session finished")

    def create_quantization_config(self):
        """Create quantization configuration for 4-bit or 8-bit training.
        
        Returns:
            BitsAndBytesConfig if quantization is enabled and supported, None otherwise.
        """
        if not (self.config.model.load_in_4bit or self.config.model.load_in_8bit):
            return None
        
        # Check if quantization is supported on this platform
        if not supports_quantization():
            self.logger.warning(
                f"Quantization requested but not supported on {self.device_type.upper()}. "
                "Quantization requires CUDA and bitsandbytes. Continuing without quantization."
            )
            # Disable quantization in config
            self.config.model.load_in_4bit = False
            self.config.model.load_in_8bit = False
            return None
            
        self.logger.info(f"Setting up {'4-bit' if self.config.model.load_in_4bit else '8-bit'} quantization...")
        
        # Guard: quantized fine-tuning requires LoRA/PEFT adapters
        if not getattr(self.config.model, 'use_lora', False):
            raise ValueError(
                "Quantized training (4-bit/8-bit) requires LoRA adapters. "
                "Set model.use_lora: true (QLoRA) or disable quantization."
            )
        
        # Import BitsAndBytesConfig only when needed (CUDA-only dependency)
        from transformers import BitsAndBytesConfig
        
        if self.config.model.load_in_4bit:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.config.model.bnb_4bit_compute_dtype),
                bnb_4bit_quant_type=self.config.model.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.config.model.bnb_4bit_use_double_quant,
            )
        elif self.config.model.load_in_8bit:
            return BitsAndBytesConfig(
                load_in_8bit=True,
            )
        
        return None

    def prepare_model_kwargs(self, quantization_config=None) -> Dict[str, Any]:
        """Prepare model loading kwargs with proper device placement.
        
        Args:
            quantization_config: Optional quantization configuration.
            
        Returns:
            Dictionary of kwargs for model loading.
        """
        torch_dtype = getattr(torch, self.config.model.torch_dtype)
        using_deepspeed = bool(self.config.training.deepspeed_config)
        
        model_kwargs = {
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": self.config.model.low_cpu_mem_usage,
            "ignore_mismatched_sizes": self.config.model.ignore_mismatched_sizes,
        }
        if self.config.model.trust_remote_code:
            model_kwargs["trust_remote_code"] = True

        attn_impl = resolve_transformers_attn_implementation(
            self.config.model.use_flash_attention,
            self.config.model.flash_attention_version,
        )
        if attn_impl is not None:
            model_kwargs["attn_implementation"] = attn_impl
            if attn_impl == "flash_attention_4":
                self.logger.info("Using Flash Attention 4.")
            elif attn_impl == "flash_attention_3":
                self.logger.info("Using Flash Attention 3.")
            elif attn_impl == "flash_attention_2":
                self.logger.info("Using Flash Attention 2.")
            elif attn_impl == "sdpa":
                self.logger.info("Using PyTorch SDPA for attention.")

        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
            # When training with DeepSpeed, let DeepSpeed/Accelerate manage device placement
            if not using_deepspeed:
                # For multi-GPU training with torchrun (no DeepSpeed)
                if is_cuda_available():
                    current_device = torch.cuda.current_device()
                    model_kwargs["device_map"] = {"": current_device}
                    self.logger.info(f"Using device_map={{'': {current_device}}} for quantized model (no DeepSpeed).")
                else:
                    model_kwargs["device_map"] = "auto"
                    self.logger.info("Using device_map=auto for quantized model (no DeepSpeed, no CUDA).")
            else:
                self.logger.info("DeepSpeed detected; not setting device_map to let DeepSpeed place parameters.")
        elif is_mps_available():
            # For MPS, we need to explicitly set device_map for proper device placement
            model_kwargs["device_map"] = "mps"
            self.logger.info("Using device_map='mps' for Apple Silicon.")
        
        return model_kwargs

    def resolved_pretrained_name(self) -> str:
        """Return the base model path for tokenizer and reference-model loading.

        PEFT adapter directories intentionally have no model ``config.json``.
        After adapter-aware model loading, ``_peft_base_model_path`` points to
        the original Hub or full-model base. Non-PEFT loads fall back to the
        configured model path.
        """
        return (
            getattr(self, "_peft_base_model_path", None)
            or self.config.model.base_model_name
        )

    def setup_tokenizer_with_model(self, model, model_name: Optional[str] = None):
        """Set up a tokenizer and safely align the model embeddings.
        
        Args:
            model: The model to resize embeddings for.
            model_name: Optional model name for loading tokenizer. Defaults to
                the resolved PEFT base model, then config.model.base_model_name.
            
        Returns:
            The configured tokenizer.
        """
        if model_name is None:
            model_name = self.resolved_pretrained_name()
            
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=getattr(self.config.model, "trust_remote_code", False)
        )
        return prepare_tokenizer_with_model(
            tokenizer,
            model,
            adapter_path=getattr(self, "_peft_adapter_path", None),
            logger=getattr(self, "logger", None),
        )

    @staticmethod
    def _deepspeed_zero_stage(ds_config: Any) -> Optional[int]:
        """Return the ZeRO optimization stage of a DeepSpeed config, or None.

        Accepts the recipe's ``deepspeed_config`` value, which may be a path to a
        JSON file or an already-parsed dict. Returns the integer stage
        (``zero_optimization.stage``) when present and parseable, otherwise None
        (no config, unreadable file, or no ``zero_optimization`` block).
        """
        if not ds_config:
            return None
        cfg = ds_config
        if isinstance(cfg, str):
            try:
                import json
                with open(cfg) as f:
                    cfg = json.load(f)
            except (OSError, ValueError):
                return None
        if not isinstance(cfg, dict):
            return None
        stage = cfg.get("zero_optimization", {}).get("stage")
        return stage if isinstance(stage, int) else None

    def _maybe_enable_deepspeed_zero3_init(self) -> None:
        """Activate HF/DeepSpeed ZeRO-3 partitioned loading before from_pretrained.

        Transformers only shards parameters at load time (via deepspeed.zero.Init,
        so each rank materializes just its 1/world_size slice) when
        ``is_deepspeed_zero3_enabled()`` is True *inside* ``from_pretrained``. That
        flag is driven by a live ``HfDeepSpeedConfig`` weak-referenced global, which
        is normally created only when ``TrainingArguments(deepspeed=...)`` is built
        -- and our trainers build that *after* the model is loaded. Without this,
        every rank loads the full checkpoint into host RAM (e.g. ~230 GB/rank for a
        30B model), which OOMs the node regardless of GPU count.

        We register the config here (and retain a strong reference on ``self`` so
        the weakref stays alive through from_pretrained) only for ZeRO-3; ZeRO-1/2,
        no DeepSpeed, and quantized/QLoRA runs (where deepspeed_config is unset) are
        left untouched. The HF Trainer later creates its own HfDeepSpeedConfig,
        harmlessly superseding this one once the model is already loaded.
        """
        if getattr(self, "_hf_deepspeed_config", None) is not None:
            return
        ds_config = self.config.training.deepspeed_config
        if self._deepspeed_zero_stage(ds_config) != 3:
            return
        # Quantized (QLoRA/8-bit) bases load to GPU via bitsandbytes and don't
        # combine cleanly with ZeRO-3 zero.Init; those runs use plain DDP. Leave
        # them on the existing path.
        if getattr(self.config.model, "load_in_4bit", False) or getattr(
            self.config.model, "load_in_8bit", False
        ):
            return
        try:
            from transformers.integrations import HfDeepSpeedConfig
        except ImportError:
            self.logger.warning(
                "deepspeed_config requests ZeRO-3 but HfDeepSpeedConfig is "
                "unavailable; falling back to full-model load on every rank."
            )
            return
        # Retain on self: transformers holds only a weakref to this object, and it
        # is what makes from_pretrained() partition parameters per rank.
        self._hf_deepspeed_config = HfDeepSpeedConfig(self._resolve_ds_auto_batch(ds_config))
        self.logger.info(
            "Registered ZeRO-3 HfDeepSpeedConfig before model load; "
            "parameters will be partitioned across ranks at from_pretrained time."
        )

    def _resolve_ds_auto_batch(self, ds_config: Any) -> Dict[str, Any]:
        """Return the DeepSpeed config as a dict with 'auto' batch fields resolved.

        ``deepspeed.zero.Init`` (invoked inside ``from_pretrained`` once ZeRO-3 is
        active) builds a full ``DeepSpeedConfig`` and asserts both ``train_batch_size
        > 0`` and ``train_batch_size == micro_batch * grad_acc * world_size``. The
        shipped config leaves the batch fields as the string ``"auto"`` for HF's
        Trainer to fill in later -- but that resolution happens when
        ``TrainingArguments`` is built, which is *after* the model loads. So at load
        time DeepSpeed compares the literal ``"auto"`` against ``0`` and raises
        ``TypeError: '>' not supported between instances of 'str' and 'int'``.

        We substitute concrete micro-batch / grad-accum values from the recipe here,
        only for the early registration, and deliberately leave ``train_batch_size``
        unset (``None``) so DeepSpeed *derives* it as ``micro * grad_acc *
        world_size`` using whatever world size it sees at that moment. We must not
        compute ``train_batch_size`` ourselves: at ``zero.Init`` time DeepSpeed's
        comm backend isn't initialized, so it reads ``world_size == 1`` regardless of
        the real ``WORLD_SIZE`` env -- pinning the product to a multi-GPU value here
        trips the equality assertion (e.g. ``16 != 1 * 8 * 1``). Letting DeepSpeed
        fill it in keeps the config internally consistent in every context. The HF
        Trainer later builds its own config from the original ``deepspeed_config``
        path and resolves ``"auto"`` as usual, so this copy doesn't affect anything
        downstream.
        """
        import json
        import copy

        cfg = ds_config
        if isinstance(cfg, str):
            with open(cfg) as f:
                cfg = json.load(f)
        cfg = copy.deepcopy(cfg)

        micro = self.config.training.per_device_train_batch_size
        accum = self.config.training.gradient_accumulation_steps
        cfg["train_micro_batch_size_per_gpu"] = micro
        cfg["gradient_accumulation_steps"] = accum
        # Let DeepSpeed derive train_batch_size from its own world size; see docstring.
        cfg["train_batch_size"] = None
        return cfg

    def load_base_model_for_training(self, model_kwargs: Dict[str, Any]):
        """Load the base model, transparently handling PEFT/LoRA checkpoints.

        When base_model_name is a local directory containing adapter_config.json,
        loads the original base model from adapter_config.base_model_name_or_path
        (so the architecture exactly matches the saved adapter weights) and stores
        the checkpoint path for apply_lora_to_model to resume from.

        When base_model_name is a plain HuggingFace ID or a non-PEFT local dir,
        behaves identically to AutoModelForCausalLM.from_pretrained.
        """
        from peft import PeftConfig

        # ZeRO-3 must be registered before from_pretrained so the model loads
        # sharded per rank instead of fully on every rank.
        self._maybe_enable_deepspeed_zero3_init()

        model_path = self.config.model.base_model_name
        self._peft_adapter_path = None
        self._peft_base_model_path = None

        adapter_config_path = os.path.join(model_path, "adapter_config.json")
        if os.path.isdir(model_path) and os.path.exists(adapter_config_path):
            peft_cfg = PeftConfig.from_pretrained(model_path)
            base_model_path = peft_cfg.base_model_name_or_path
            self.logger.info(
                "Detected PEFT checkpoint; loading base model from %s", base_model_path
            )
            self._peft_adapter_path = model_path
            self._peft_base_model_path = base_model_path
            # ignore_mismatched_sizes is not needed when loading the base model clean.
            clean_kwargs = {k: v for k, v in model_kwargs.items() if k != "ignore_mismatched_sizes"}
            return self._auto_model_class.from_pretrained(base_model_path, **clean_kwargs)

        return self._auto_model_class.from_pretrained(model_path, **model_kwargs)

    @staticmethod
    def _exclude_patterns_as_regex(patterns) -> Optional[str]:
        """Preserve PEFT's string-regex and list-suffix exclusion semantics."""
        if not patterns:
            return None
        if isinstance(patterns, str):
            return patterns
        return "|".join(
            rf"(?:.*\.)?{re.escape(name)}"
            for name in patterns
        )

    def _freeze_named_encoder_subtrees(
        self, model, encoder_attrs: Iterable[str], modality: str
    ) -> list[str]:
        """Freeze every matching encoder subtree and return its module path."""
        attrs = set(encoder_attrs)
        found = []
        for path, module in model.named_modules():
            if not path or path.rsplit(".", 1)[-1] not in attrs:
                continue
            # A nested match is already covered by its matched parent.
            if any(path.startswith(f"{parent}.") for parent in found):
                continue
            if not hasattr(module, "parameters"):
                continue
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            found.append(path)
            self.logger.info(f"Froze {modality} encoder: {path}")
        return found

    def _add_lora_subtree_exclusions(self, module_paths: Iterable[str]) -> None:
        """Merge frozen subtree paths into PEFT's exclusion regex."""
        if not getattr(self.config.model, "use_lora", False):
            return

        attrs = sorted({path.rsplit(".", 1)[-1] for path in module_paths})
        if not attrs:
            return
        frozen_regex = "|".join(
            rf"(?:.*\.)?{re.escape(attr)}(?:\..*)?" for attr in attrs
        )
        existing = self._exclude_patterns_as_regex(
            getattr(self.config.model, "lora_exclude_modules", None)
        )
        combined = rf"(?:{existing})|(?:{frozen_regex})" if existing else frozen_regex
        self.config.model.lora_exclude_modules = combined
        self.logger.info(
            f"Excluding frozen encoder subtrees from LoRA injection: {combined!r}"
        )

    def prepare_model_for_modalities(
        self,
        model,
        *,
        use_vision: bool,
        use_audio: bool,
        freeze_vision: bool = False,
    ):
        """Freeze and LoRA-exclude encoders the run's collator will not feed.

        ``freeze_vision`` is the explicit VLM recipe override: it freezes vision
        even when image/video inputs are present. Audio is otherwise frozen only
        when the collator does not supply audio inputs.
        """
        frozen_paths = []
        if not use_vision:
            frozen_paths.extend(
                self._freeze_named_encoder_subtrees(
                    model, self._VISION_UNUSED_ATTRS, "vision"
                )
            )
        elif freeze_vision:
            # Keep the active modality projector trainable; only the explicit
            # recipe's encoder-freeze behavior applies when vision is in use.
            frozen_paths.extend(
                self._freeze_named_encoder_subtrees(
                    model, self._VISION_ENCODER_ATTRS, "vision"
                )
            )
        if not use_audio:
            frozen_paths.extend(
                self._freeze_named_encoder_subtrees(
                    model, self._AUDIO_UNUSED_ATTRS, "audio"
                )
            )
        # Remember the frozen leaf attrs so a later PEFT-adapter resume can
        # re-freeze the same subtrees (the exclusion regex only governs fresh
        # LoRA injection, not adapters reloaded from a checkpoint).
        self._frozen_encoder_attrs = sorted(
            {path.rsplit(".", 1)[-1] for path in frozen_paths}
        )
        self._add_lora_subtree_exclusions(frozen_paths)
        return model

    def _refreeze_frozen_encoder_subtrees(self, model) -> None:
        """Re-freeze encoder subtrees after resuming a PEFT adapter.

        ``prepare_model_for_modalities`` froze the base towers and set an
        exclude_modules regex, but that regex only governs *fresh* LoRA
        injection via ``get_peft_model``. Resuming with
        ``peft_model_from_pretrained(..., is_trainable=True)`` reloads whatever
        adapters the checkpoint holds -- including any inside the towers from a
        pre-fix run -- and marks them trainable, reproducing the DDP
        unused-parameter failure. Freezing the same subtrees again drops those
        reloaded adapters back out of the gradient graph.
        """
        attrs = getattr(self, "_frozen_encoder_attrs", None)
        if not attrs:
            return
        self._freeze_named_encoder_subtrees(model, attrs, "resumed")

    def apply_lora_to_model(self, model, task_type: TaskType = TaskType.CAUSAL_LM,
                            quantization_config: Optional[BitsAndBytesConfig] = None):
        """Apply LoRA/QLoRA to a model.

        When a PEFT checkpoint was detected during load_base_model_for_training,
        resumes from that adapter instead of creating a new one.

        Args:
            model: The model to apply LoRA to.
            task_type: The task type for LoRA (CAUSAL_LM or SEQ_CLS).
            quantization_config: Optional quantization configuration to determine if using QLoRA.

        Returns:
            The model with LoRA applied.
        """
        if not getattr(self.config.model, 'use_lora', False):
            return model

        peft_adapter_path = getattr(self, '_peft_adapter_path', None)
        if peft_adapter_path is not None:
            self.logger.info("Loading existing PEFT adapter from %s", peft_adapter_path)
            model = peft_model_from_pretrained(model, peft_adapter_path, is_trainable=True)
            # A checkpoint from before the modality fix may carry adapters inside
            # the frozen vision/audio towers; re-freeze them so DDP does not see
            # trainable-but-unused parameters.
            self._refreeze_frozen_encoder_subtrees(model)
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            self.logger.info(
                "PEFT adapter loaded - Trainable params: %s / %s (%.2f%%)",
                f"{trainable_params:,}", f"{total_params:,}",
                100 * trainable_params / total_params,
            )
            if trainable_params == 0:
                raise ValueError("No trainable parameters after loading PEFT adapter.")
            return model

        self.logger.info("Applying LoRA configuration...")
        
        # Prepare model for k-bit training if using quantization
        if self.config.model.load_in_4bit or self.config.model.load_in_8bit:
            self.logger.info("Preparing model for k-bit training (QLoRA)...")
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=self.config.training.gradient_checkpointing
            )
            # Ensure input gradients are enabled for k-bit training flows
            try:
                model.enable_input_require_grads()
            except Exception:
                pass
        
        # Create LoRA config
        lora_kwargs = dict(
            r=self.config.model.lora_r,
            lora_alpha=self.config.model.lora_alpha,
            lora_dropout=self.config.model.lora_dropout,
            target_modules=self.config.model.lora_target_modules,
            bias=self.config.model.lora_bias,
            task_type=task_type,
        )
        # exclude_modules keeps target-module name matching (e.g. q_proj) from
        # leaking into submodules we must not adapt -- notably a VLM's frozen
        # vision tower, whose attention projections share those names. Only pass
        # it when set so we stay compatible with peft versions lacking the field.
        exclude_modules = getattr(self.config.model, "lora_exclude_modules", None)
        if exclude_modules:
            lora_kwargs["exclude_modules"] = exclude_modules
        lora_config = LoraConfig(**lora_kwargs)
        # Gemma4ClippableLinear (E-series language + vision/audio towers) is an
        # nn.Module wrapping inner .linear. Register it so q_proj/etc. still
        # match; PEFT adapts the inner linear instead of raising.
        register_clippable_linear_lora(lora_config)

        # Apply LoRA to model
        model = get_peft_model(model, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        self.logger.info(f"{'QLoRA' if quantization_config else 'LoRA'} applied - "
                       f"Trainable params: {trainable_params:,} / {total_params:,} "
                       f"({100 * trainable_params / total_params:.2f}%)")

        # Safety check: ensure we actually have trainable parameters
        if trainable_params == 0:
            target_modules = self.config.model.lora_target_modules
            self.logger.error(
                "No trainable parameters detected after applying LoRA. "
                f"target_modules={target_modules}."
            )
            raise ValueError(
                "LoRA injection resulted in zero trainable parameters. "
                "This usually means lora_target_modules do not match your model's module names. "
                "For LLaMA-class models, typical targets are: q_proj, k_proj, v_proj, o_proj, "
                "gate_proj, up_proj, down_proj."
            )
        
        return model

    def disable_cache_for_gradient_checkpointing(self, model):
        """Disable model cache when using gradient checkpointing.
        
        Args:
            model: The model to configure.
        """
        if getattr(self.config.training, "gradient_checkpointing", False):
            try:
                model.config.use_cache = False
            except Exception:
                pass

    def build_callbacks(self) -> list:
        """Build trainer callbacks from config (e.g. S3 upload).

        Also attaches the observation-only DebugCallback, which emits verbose
        training diagnostics (config/arch, decoded first batches, tokenization
        sanity, loss/masking stats, optimizer/scheduler, distributed layout,
        memory/perf, and progress) at INFO. It never mutates training state and
        every hook is wrapped so a logging failure can't crash the run. Set
        FAI_RL_DISABLE_DEBUG_CALLBACK=1 to skip it.
        """
        callbacks = []
        s3_cb = build_s3_callback(self.config.s3)
        if s3_cb is not None:
            self.logger.info(
                "S3 upload enabled -> s3://%s/%s",
                self.config.s3.bucket, self.config.s3.prefix,
            )
            callbacks.append(s3_cb)

        if os.environ.get("FAI_RL_DISABLE_DEBUG_CALLBACK") != "1":
            from utils.debug_callback import DebugCallback
            callbacks.append(DebugCallback(self.logger, self.config))
            self.logger.info(
                "Debug diagnostics enabled (INFO); set FAI_RL_DISABLE_DEBUG_CALLBACK=1 to disable."
            )
        if self.supports_early_stopping:
            from utils.early_stopping import build_early_stopping_callback

            es_cb = build_early_stopping_callback(self.config.training)
            if es_cb is not None:
                callbacks.append(es_cb)
                self.logger.info(
                    "Early stopping enabled (patience=%s, threshold=%s, eval_split_ratio=%s)",
                    self.config.training.early_stopping_patience,
                    self.config.training.early_stopping_threshold,
                    self.config.training.eval_split_ratio,
                )
        return callbacks

    @abstractmethod
    def setup_model(self):
        """Setup model and tokenizer. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def setup_data(self):
        """Setup training data. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def setup_trainer(self):
        """Setup the specific trainer. Must be implemented by subclasses."""
        pass

    def train_with_resume(self):
        """Delegate to HF/TRL, passing a resume path only when explicitly selected."""
        checkpoint = getattr(self.config.training, "resume_from_checkpoint", None)
        if checkpoint:
            return self.trainer.train(resume_from_checkpoint=checkpoint)
        return self.trainer.train()

    @abstractmethod
    def train(self):
        """Run training. Must be implemented by subclasses."""
        pass

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with wandb cleanup."""
        self.cleanup_wandb()
