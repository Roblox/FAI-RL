# rl_finetuning/core/config.py
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Literal, Union
import yaml
import sys
import os

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config_validation import (
    validate_api_config,
    validate_structured_output_config,
    validate_video_sampling,
)


@dataclass
class ModelConfig:
    """Configuration for model settings."""
    base_model_name: str
    torch_dtype: str = "bfloat16"
    low_cpu_mem_usage: bool = True
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    use_flash_attention: bool = False
    # FlashAttention generation used when use_flash_attention is True: 2, 3, or 4.
    # 3 needs flash-attn-3 and a Hopper (sm90) GPU; 4 needs flash-attn-4 and a
    # Blackwell (sm100+) GPU. Either falls back to 2 otherwise. 3 and 4 support
    # fewer head dims than 2, so enable them per model; an unsupported head dim
    # fails at the first forward pass.
    flash_attention_version: int = 2
    # Quantization configuration for QLoRA
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    
    # S3 connection overrides (only used when base_model_name starts with s3://).
    # When unset, boto3 uses its default credential/region resolution chain.
    s3_region: Optional[str] = None
    s3_endpoint_url: Optional[str] = None

    ignore_mismatched_sizes: bool = False

    # Run custom Python code shipped in the model repo (auto_map in its
    # config/tokenizer/processor files). Required by checkpoints whose
    # tokenizer or processor has no native transformers class, such as
    # Qwen4's tiktoken-based Qwen4Tokenizer.
    trust_remote_code: bool = False

    # LoRA configuration
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None
    # Module name patterns to exclude from LoRA injection even if they match
    # lora_target_modules. Needed for multimodal backbones, where unused/frozen
    # vision and audio towers can have projections named like the language
    # model's (q_proj/k_proj/...). SFT and DPO trainers merge unused encoder
    # subtrees into this setting before adapter injection.
    #
    # A list matches leaf module names (suffix match); a single string is treated
    # by PEFT as a regex full-matched against the whole module path, which is what
    # you need to exclude an entire subtree such as ".*vision_tower.*".
    lora_exclude_modules: Optional[Union[str, List[str]]] = None
    lora_bias: str = "none"

    # Multimodal (vision-language) configuration. When True in sft_vlm, the
    # vision encoder is frozen even when the collator feeds images/videos. Text
    # SFT/DPO always freeze unused vision and audio encoders independently.
    freeze_vision_tower: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_model_name": self.base_model_name,
            "torch_dtype": self.torch_dtype,
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "load_in_8bit": self.load_in_8bit,
            "load_in_4bit": self.load_in_4bit,
            "use_flash_attention": self.use_flash_attention,
            "flash_attention_version": self.flash_attention_version,
            "bnb_4bit_compute_dtype": self.bnb_4bit_compute_dtype,
            "bnb_4bit_quant_type": self.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": self.bnb_4bit_use_double_quant,
            "s3_region": self.s3_region,
            "s3_endpoint_url": self.s3_endpoint_url,
            "ignore_mismatched_sizes": self.ignore_mismatched_sizes,
            "trust_remote_code": self.trust_remote_code,
            "use_lora": self.use_lora,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_target_modules": self.lora_target_modules,
            "lora_exclude_modules": self.lora_exclude_modules,
            "lora_bias": self.lora_bias,
            "freeze_vision_tower": self.freeze_vision_tower,
        }


@dataclass
class DatasetInfo:
    """Configuration for a single dataset."""
    name: str
    split: str = "train"
    subset: Optional[str] = None
    text_column: str = "text"
    prompt_column: str = "prompt"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"
    answer_column: str = "answer"
    # Text columns used to build each example. For sft_vlm, dataset_columns names
    # the columns whose values fill the system_prompt .format() template (e.g.
    # dataset_columns: [question, response] with a "...{question}...{response}"
    # template). When no system_prompt is set, the column values are concatenated
    # in order. In legacy flat mode this is one training turn (loss over the whole
    # sequence); in split mode (DataConfig.user_prompt/assistant_prompt set) these
    # same columns fill the user/assistant/system templates and loss is
    # completion-only.
    dataset_columns: Optional[List[str]] = None

    # Multimodal (sft_vlm) image columns. image_columns names one or more columns,
    # each holding an HTTP(S) URL, an s3:// URI, a local path, raw bytes, a PIL
    # image, or a list thereof. Every image found across these columns (in order)
    # is attached to the row, so a single row may carry multiple images.
    image_columns: Optional[List[str]] = None

    # Multimodal (sft_vlm) video columns. video_columns names one or more columns,
    # each holding an HTTP(S) URL, an s3:// URI, a local path, or a list thereof,
    # pointing at a video file. Every video found across these columns (in order)
    # is attached to the row and sampled to frames (see DataConfig.video_num_frames).
    video_columns: Optional[List[str]] = None

    # S3 connection overrides (only used when name starts with s3://).
    # When unset, boto3 uses its default credential/region resolution chain.
    s3_region: Optional[str] = None
    s3_endpoint_url: Optional[str] = None


@dataclass
class DataConfig:
    """Configuration for dataset settings."""
    datasets: List[DatasetInfo] = field(default_factory=list)
    max_length: int = 512
    max_prompt_length: int = 256
    remove_unused_columns: bool = False
    system_prompt: Optional[str] = None
    # Split (chat) mode for SFT. When BOTH user_prompt and assistant_prompt are
    # set, each row is built as a conversational prompt/completion pair instead of
    # one flat turn, and loss is computed only on the assistant completion (the
    # prompt is masked). Both are str.format() templates keyed by each dataset's
    # dataset_columns, exactly like system_prompt (e.g. user_prompt: "{question}",
    # assistant_prompt: "{response}"). In this mode system_prompt, if set, becomes
    # a real system-role turn (still .format()-templated). When both are unset the
    # trainers stay in the legacy flat-template mode (system_prompt is the single
    # turn, loss over the whole sequence). Setting exactly one raises a config
    # error (see __post_init__).
    user_prompt: Optional[str] = None
    assistant_prompt: Optional[str] = None
    # Conversational (tool-calling) text SFT. messages_column names a column of
    # OpenAI-format chat messages: system/user/assistant/tool roles, assistant
    # tool_calls, and an optional per-message weight (0 keeps an assistant turn
    # as history only). Every other assistant turn becomes one example with loss
    # on that turn alone. tools_column optionally names per-row OpenAI function
    # definitions. system_prompt, if set, is prepended to conversations that
    # lack a system message (verbatim, not a template). Exclusive with
    # user/assistant_prompt.
    messages_column: Optional[str] = None
    tools_column: Optional[str] = None
    dataset_num_proc: int = 1

    # Multimodal (sft_vlm) image-fetch settings. image_cache_dir, when set,
    # caches downloaded images on disk so they are not re-fetched every epoch.
    image_cache_dir: Optional[str] = None
    image_fetch_timeout: int = 10
    image_fetch_retries: int = 3
    # If set, downscale any fetched image whose width*height exceeds this many
    # pixels (preserving aspect ratio). Bounds the number of vision tokens /
    # sequence length so high-resolution images don't blow up memory.
    max_image_pixels: Optional[int] = None
    # S3 connection overrides used when an image value is an s3:// URI (e.g.
    # PNGs stored in a bucket). Independent of each dataset's s3_region /
    # s3_endpoint_url (which govern the dataset file). When unset, boto3 uses
    # its default credential/region resolution chain.
    image_s3_region: Optional[str] = None
    image_s3_endpoint_url: Optional[str] = None

    # Multimodal (sft_vlm) video-fetch settings. video_cache_dir, when set, caches
    # downloaded video files on disk so a URL is not re-fetched every epoch.
    video_cache_dir: Optional[str] = None
    video_fetch_timeout: int = 10
    video_fetch_retries: int = 3
    # Frame sampling: sample video_num_frames uniformly, OR video_fps frames per
    # second (fps takes priority when both are set). Bounds the number of vision
    # tokens / sequence length so long videos don't blow up memory.
    video_num_frames: Optional[int] = 8
    video_fps: Optional[float] = None
    # Decode backend for transformers.video_utils.load_video ("pyav" is installed
    # and handles URL/local/most codecs).
    video_backend: str = "pyav"
    # S3 connection overrides used when a video value is an s3:// URI. Independent
    # of each dataset's s3_region / s3_endpoint_url (which govern the dataset file).
    video_s3_region: Optional[str] = None
    video_s3_endpoint_url: Optional[str] = None

    def __post_init__(self):
        # Split (chat) mode is both-or-neither: rendering a prompt/completion pair
        # requires both a user turn and an assistant turn.
        if bool(self.user_prompt) != bool(self.assistant_prompt):
            missing = "assistant_prompt" if self.user_prompt else "user_prompt"
            raise ValueError(
                "data.user_prompt and data.assistant_prompt must be set together "
                f"(missing: {missing}). Set both to enable split/completion-only "
                "mode, or neither to use the legacy flat system_prompt template."
            )
        if self.messages_column and self.split_mode:
            raise ValueError(
                "data.messages_column cannot be combined with data.user_prompt/"
                "assistant_prompt; conversations already contain every turn"
            )
        if self.tools_column and not self.messages_column:
            raise ValueError("data.tools_column requires data.messages_column")
        validate_video_sampling(
            "data",
            any(ds.video_columns for ds in self.datasets),
            self.video_num_frames,
            self.video_fps,
        )

    @property
    def split_mode(self) -> bool:
        """True when user/assistant turns are split (completion-only loss)."""
        return bool(self.user_prompt) and bool(self.assistant_prompt)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "datasets": [
                {
                    "name": ds.name,
                    "split": ds.split,
                    "subset": ds.subset,
                    "text_column": ds.text_column,
                    "prompt_column": ds.prompt_column,
                    "chosen_column": ds.chosen_column,
                    "rejected_column": ds.rejected_column,
                    "answer_column": ds.answer_column,
                    "dataset_columns": ds.dataset_columns,
                    "image_columns": ds.image_columns,
                    "video_columns": ds.video_columns,
                    "s3_region": ds.s3_region,
                    "s3_endpoint_url": ds.s3_endpoint_url,
                }
                for ds in self.datasets
            ],
            "max_length": self.max_length,
            "max_prompt_length": self.max_prompt_length,
            "remove_unused_columns": self.remove_unused_columns,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "assistant_prompt": self.assistant_prompt,
            "messages_column": self.messages_column,
            "tools_column": self.tools_column,
            "dataset_num_proc": self.dataset_num_proc,
            "image_cache_dir": self.image_cache_dir,
            "image_fetch_timeout": self.image_fetch_timeout,
            "image_fetch_retries": self.image_fetch_retries,
            "max_image_pixels": self.max_image_pixels,
            "image_s3_region": self.image_s3_region,
            "image_s3_endpoint_url": self.image_s3_endpoint_url,
            "video_cache_dir": self.video_cache_dir,
            "video_fetch_timeout": self.video_fetch_timeout,
            "video_fetch_retries": self.video_fetch_retries,
            "video_num_frames": self.video_num_frames,
            "video_fps": self.video_fps,
            "video_backend": self.video_backend,
            "video_s3_region": self.video_s3_region,
            "video_s3_endpoint_url": self.video_s3_endpoint_url,
        }


@dataclass
class TrainingConfig:
    """Configuration for training settings."""
    output_dir: str
    algorithm: Optional[str] = None
    
    # Training hyperparameters
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1e-6
    num_train_epochs: int = 3
    max_steps: int = -1
    warmup_steps: int = 50
    
    # GRPO/GSPO specific parameters (optional for other algorithms)
    num_generations: int = 8                    # Number of generations for GRPO/GSPO
    
    # Shared GRPO/GSPO parameters
    beta: float = 0.0                           # KL regularization coefficient
    temperature: float = 1.0                    # Rollout sampling temperature; also scales logits for the policy log-probs

    # GSPO specific parameters (optional for other algorithms)
    # Reference: https://swift.readthedocs.io/en/v3.7/Instruction/GRPO/AdvancedResearch/GSPO.html
    epsilon: float = 3e-4                       # from paper section 5.1
    epsilon_high: float = 4e-4                  # from paper section 5.1
    steps_per_generation: int = 4               # each batch of rollout data is partitioned into four minibatches for gradient updates
    importance_sampling_level: str = "sequence" # GSPO uses sequence-level importance sampling

    # vLLM rollout generation for GRPO / grpo_vlm / GSPO (CUDA only; install the
    # vllm extra). "colocate" runs a vLLM engine inside every training process,
    # sharing its GPU. "server" sends rollouts to a separately launched
    # `trl vllm-serve` and pushes the updated weights to it over NCCL.
    use_vllm: bool = False
    vllm_mode: Literal["colocate", "server"] = "colocate"
    # colocate only: share of each GPU vLLM reserves for its weights and KV cache.
    vllm_gpu_memory_utilization: float = 0.3
    vllm_tensor_parallel_size: int = 1
    # colocate only: vLLM context length. None uses the model's maximum; a value
    # near data.max_length shrinks the KV cache vLLM must fit.
    vllm_max_model_length: Optional[int] = None
    # colocate only: offload vLLM weights and KV cache during the optimizer step.
    vllm_enable_sleep_mode: bool = False
    # server only: vllm_server_base_url, when set, overrides host and port.
    vllm_server_base_url: Optional[str] = None
    vllm_server_host: str = "0.0.0.0"
    vllm_server_port: int = 8000
    vllm_server_timeout: float = 240.0
    
    # Logging and inference
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500

    # Evaluation and early stopping (SFT / CPT / DPO / sft_vlm).
    # eval_enabled holds out eval_split_ratio of the mapped train set and logs
    # eval_loss every eval_steps. early_stopping independently controls whether
    # regressions stop training. None preserves legacy recipes by mirroring
    # early_stopping: old ``early_stopping: false`` recipes still use all rows.
    eval_enabled: Optional[bool] = None
    early_stopping: bool = True
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.0
    eval_split_ratio: float = 0.1
    metric_for_best_model: str = "eval_loss"
    
    # Optimization
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    
    # DeepSpeed config path. If set, the launcher uses `deepspeed --num_gpus=N`
    # with this config; if unset, the launcher uses plain `torchrun` (DDP).
    # LoRA recipes leave this unset (DDP replicates the frozen base on every
    # GPU and only allreduces the small adapter grads). Full-FT recipes
    # typically point this at configs/deepspeed/zero1_config.json (sharded
    # optimizer states, no parameter sharding). configs/deepspeed/zero3_config.json
    # is available as an escape hatch but is NOT recommended for LoRA on MoE
    # models -- per-rank expert routing diverges and the _ALLGATHER_BASE
    # collective deadlocks.
    deepspeed_config: Optional[str] = None
    
    # DataLoader
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False
    dataloader_drop_last: bool = True
    
    # DDP
    ddp_find_unused_parameters: bool = False

    # Miscellaneous
    save_only_model: bool = True
    # Explicit Trainer-state resume; base_model_name weight loading is unchanged.
    resume_from_checkpoint: Optional[str] = None
    prediction_loss_only: bool = True

    # Training engine. "trl" runs the TRL trainer classes; "native" runs the
    # engine primitive loop (engine.cookbook). custom is native-only. The
    # native engine supports single-device and torchrun DDP, not DeepSpeed.
    backend: Literal["trl", "native"] = "trl"
    # algorithm: custom -> "package.module:function" called as fn(config, logger).
    entrypoint: Optional[str] = None
    # Native engine: max padded tokens per forward pass (None = one pass per call).
    micro_batch_tokens: Optional[int] = None

    def __post_init__(self):
        if self.eval_enabled is None:
            self.eval_enabled = self.early_stopping
        if self.early_stopping and not self.eval_enabled:
            raise ValueError("training.early_stopping requires eval_enabled: true")
        if self.temperature <= 0:
            raise ValueError(f"training.temperature must be > 0, got {self.temperature}")
        if self.backend not in ("trl", "native"):
            raise ValueError(f"training.backend must be 'trl' or 'native', got {self.backend!r}")
        if self.entrypoint is not None:
            module_name, separator, function_name = self.entrypoint.partition(":")
            if not separator or not module_name or not function_name:
                raise ValueError(
                    "training.entrypoint must use 'package.module:function_name'"
                )
        if self.micro_batch_tokens is not None and self.micro_batch_tokens <= 0:
            raise ValueError("training.micro_batch_tokens must be positive when set")
        if self.vllm_mode not in ("colocate", "server"):
            raise ValueError(
                f"training.vllm_mode must be 'colocate' or 'server', got {self.vllm_mode!r}"
            )
        if not 0 < float(self.vllm_gpu_memory_utilization) <= 1:
            raise ValueError(
                "training.vllm_gpu_memory_utilization must be in (0, 1], "
                f"got {self.vllm_gpu_memory_utilization}"
            )
        if self.vllm_tensor_parallel_size < 1:
            raise ValueError("training.vllm_tensor_parallel_size must be at least 1")
        if self.vllm_max_model_length is not None and self.vllm_max_model_length <= 0:
            raise ValueError("training.vllm_max_model_length must be positive when set")
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


@dataclass
class RewardAPIConfig:
    """HTTP reward service configuration for GRPO and GSPO."""
    endpoint: str
    headers: Dict[str, str] = field(default_factory=dict)
    extra_body: Dict[str, Any] = field(default_factory=dict)
    response_field: str = "rewards"
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0
    verify_ssl: bool = True

    def __post_init__(self):
        if not self.endpoint:
            raise ValueError("reward_api.endpoint is required")
        validate_api_config(self)
        if self.headers and not self.endpoint.startswith("https://"):
            raise ValueError(
                "reward_api.endpoint must use https when headers are configured"
            )
        if self.timeout_seconds <= 0:
            raise ValueError("reward_api.timeout_seconds must be greater than zero")
        if self.max_retries < 0:
            raise ValueError("reward_api.max_retries cannot be negative")
        if self.retry_backoff_seconds < 0:
            raise ValueError("reward_api.retry_backoff_seconds cannot be negative")

    @property
    def api_endpoint(self) -> str:
        """Compatibility alias for the shared API configuration validator."""
        return self.endpoint

    def to_dict(self) -> Dict[str, Any]:
        values = {
            key: value for key, value in self.__dict__.items() if not key.startswith('_')
        }
        values["headers"] = {key: "***" for key in self.headers}
        return values


@dataclass
class LocalRewardFunctionConfig:
    """Trusted local Python reward callable configuration for FAI-RL."""
    function: str
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        module_name, separator, function_name = self.function.partition(":")
        if not separator or not module_name or not function_name:
            raise ValueError(
                "local_reward_function.function must use 'module.path:function_name'"
            )
        reserved = {"prompts", "completions", "logger"}
        conflicts = reserved.intersection(self.kwargs)
        if conflicts:
            raise ValueError(
                "local_reward_function.kwargs cannot override reserved arguments: "
                f"{', '.join(sorted(conflicts))}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            key: value for key, value in self.__dict__.items() if not key.startswith('_')
        }


@dataclass
class WandbConfig:
    """Configuration for Weights & Biases logging."""
    enabled: bool = True
    project: str = "rl"
    entity: Optional[str] = None
    name: Optional[str] = None
    tags: list = field(default_factory=list)
    # Optional W&B API key. If set in the recipe, it is exported as the
    # WANDB_API_KEY env var before wandb.init so non-interactive runs can
    # authenticate without a prior `wandb login`. Falls back to the existing
    # env var if left as None.
    api_key: Optional[str] = None
    # W&B server base URL. Defaults to the public SaaS endpoint; override for
    # self-hosted / dedicated cloud deployments. Exported as WANDB_BASE_URL
    # before wandb.init so HF Trainer / TRL subprocesses also pick it up.
    base_url: str = "https://api.wandb.ai"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "project": self.project,
            "entity": self.entity,
            "name": self.name,
            "tags": self.tags,
            # Redact api_key to avoid leaking secrets into logs / saved configs.
            "api_key": "***" if self.api_key else None,
            "base_url": self.base_url,
        }


@dataclass
class S3Config:
    """Configuration for uploading checkpoints to S3."""
    enabled: bool = False
    bucket: str = ""
    prefix: str = ""
    region: Optional[str] = None
    endpoint_url: Optional[str] = None
    upload_final_model: bool = True
    upload_checkpoints: bool = True
    delete_local_after_upload: bool = False

    # Upload backend.
    #   "auto"   -> use s5cmd if it's on $PATH, else boto3
    #   "s5cmd"  -> always use s5cmd (errors if not installed)
    #   "boto3"  -> always use boto3 (slow but no extra binary)
    # On EKS pods we measured s5cmd ~1.25 GiB/s vs boto3 ~150 MiB/s for the
    # same workload (Qwen3-30B final/ dir, 90 GiB), so "auto" is a safe default.
    uploader: Literal["auto", "boto3", "s5cmd"] = "auto"

    # Identifies the run in each checkpoint's upload manifest; --auto-resume
    # restores only checkpoints with a matching one. Empty means a hash of the
    # recipe, so a restart matches and a rerun with changes does not.
    run_fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


@dataclass
class InferenceConfig:
    """Configuration for inference settings."""
    # Model configuration - either model_paths (for local models) or model (for API models)
    # model_paths: List of checkpoint paths for batch inference
    model_paths: Optional[List[str]] = None
    model: Optional[str] = None
    # Run custom Python code shipped in the model repo, as model.trust_remote_code
    # does for training. Required to load Qwen4's processor and tokenizer.
    trust_remote_code: bool = False
    
    # API configuration. API mode is enabled by model plus api_key or
    # api_key_env (the name of an env var holding the key, read at run time so
    # the key never appears in the recipe).
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    api_auth_header: str = "Authorization"
    api_auth_prefix: str = "Bearer "
    api_extra_headers: Dict[str, str] = field(default_factory=dict)
    api_extra_body: Dict[str, Any] = field(default_factory=dict)  # Merged into the request JSON
    api_timeout_seconds: float = 120.0
    # Retries on 429, 408, 5xx, timeouts and connection errors, with
    # exponential backoff and jitter; Retry-After is honored.
    api_max_retries: int = 6
    api_retry_backoff_seconds: float = 2.0
    api_concurrency: int = 1  # Concurrent in-flight requests
    api_requests_per_minute: Optional[int] = None  # Client-side request rate cap
    api_max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    # Per-row API output columns.
    row_id_column: str = "__row_id"  # 0-based index of the input row
    status_column: str = "__status"  # "ok", "truncated", "filtered" or "error"
    error_column: str = "__error"
    finish_reason_column: str = "__finish_reason"
    usage_columns: str = "__"  # Prefix of the prompt_tokens / completion_tokens columns
    # When set, ok rows carry the system/user/assistant conversation as a JSON
    # list in this column (the SFT trainer's data.messages_column format).
    messages_output_column: Optional[str] = None
    # API mode only. >0 flushes every N finished rows to shards/part-NNNNN.jsonl
    # next to output_file (and S3) and resumes by skipping their row ids
    # ("error" rows are sent again).
    shard_rows: int = 0
    # API mode only. Progress JSON written after every shard; a bare file name
    # is placed next to output_file.
    progress_file: Optional[str] = None
    
    # Dataset configuration
    dataset_name: str = "Roblox/FAI-RL-inference-dataset"
    dataset_subset: Optional[str] = None
    dataset_split: str = "test"
    max_rows: Optional[int] = None  # Only the first N rows of the split are processed
    output_file: str = "outputs/inference_results.json"
    system_prompt: str = ""
    # Split (chat) mode. When user_prompt is set, inference builds each row as a
    # chat conversation instead of one flat prompt: system_prompt (if set) becomes
    # a system-role turn and user_prompt a user-role turn, both str.format()
    # templates keyed by dataset_columns (e.g. user_prompt: "{prompt}"). The model
    # generates the assistant turn, so unlike the SFT trainer there is no
    # assistant_prompt. When user_prompt is unset, inference stays in the legacy
    # flat mode (system_prompt is the single templated prompt). See split_mode.
    user_prompt: Optional[str] = None
    # Tool-calling mode. messages_column holds OpenAI-format conversations (the
    # SFT trainer's format) and tools_column their function definitions. Each
    # row's conversation, minus trailing assistant turns, is rendered with its
    # tools and the model generates the next assistant turn. system_prompt is
    # prepended verbatim to conversations without a system message.
    messages_column: Optional[str] = None
    tools_column: Optional[str] = None

    # Dataset column configuration
    dataset_columns: List[str] = field(default_factory=lambda: ["persona", "prompt"])
    response_column: str = "response"
    confidence_column: str = "confidence"  # Geometric mean generated-token probability
    tool_calls_column: str = "__tool_calls"  # messages_column only: parsed calls as JSON
    # Structured-output columns, written only when json_schema is set.
    parse_ok_column: str = "__parse_ok"  # Whether the response is schema-valid JSON
    schema_error_column: str = "__schema_error"  # Why the row failed, empty when valid
    # Thinking text before </think> (json_schema) or the API's reasoning_content
    reasoning_column: str = "__reasoning"
    checkpoint_column: str = "checkpoint"  # Column name for checkpoint identifier in multi-checkpoint inference

    # Multimodal (VLM) inference. Setting image_columns enables VLM mode: it names
    # one or more dataset columns, each holding an HTTP(S) URL, an s3:// URI, a
    # local path, raw bytes, or a list thereof. Every image found across these
    # columns (in order) is fetched into PIL and fed to the processor alongside the
    # templated text prompt, so a single row may carry multiple images. The fetch
    # knobs mirror DataConfig's. When image_columns is unset, inference runs
    # text-only exactly as before. Mirrors the sft_vlm trainer's image_columns.
    image_columns: Optional[List[str]] = None
    image_cache_dir: Optional[str] = None
    image_fetch_timeout: int = 10
    image_fetch_retries: int = 3
    max_image_pixels: Optional[int] = None
    # S3 overrides for image values that are s3:// URIs (e.g. PNGs in a bucket).
    # When unset, boto3 uses its default credential/region resolution chain.
    image_s3_region: Optional[str] = None
    image_s3_endpoint_url: Optional[str] = None

    # Multimodal (VLM) video inference. Setting video_columns enables VLM mode: it
    # names one or more dataset columns, each holding an HTTP(S) URL, an s3:// URI,
    # a local path, or a list thereof, pointing at a video file. Every video found
    # is sampled to frames and fed to the processor alongside the templated text
    # prompt. Knobs mirror DataConfig's. Mirrors the sft_vlm trainer's video_columns.
    video_columns: Optional[List[str]] = None
    video_cache_dir: Optional[str] = None
    video_fetch_timeout: int = 10
    video_fetch_retries: int = 3
    video_num_frames: Optional[int] = 8
    video_fps: Optional[float] = None
    video_backend: str = "pyav"
    video_s3_region: Optional[str] = None
    video_s3_endpoint_url: Optional[str] = None

    # S3 connection settings (used when model_paths entries start with s3://)
    s3_region: Optional[str] = None
    s3_endpoint_url: Optional[str] = None

    # S3 result upload settings
    s3_upload_results: bool = False
    s3_bucket: str = ""
    s3_prefix: str = ""
    s3_uploader: str = "auto"

    # Generation parameters. In API mode a None temperature / top_p is omitted
    # from the request.
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.9
    max_new_tokens: int = 200
    do_sample: bool = True
    # Optional chat-template switch used by hybrid reasoning models such as
    # Qwen. None preserves the model/template default and avoids passing a
    # model-specific kwarg to existing templates.
    enable_thinking: Optional[bool] = None
    # Optional JSON Schema (a mapping or JSON string) enforced while decoding.
    json_schema: Optional[Union[str, Dict[str, Any]]] = None
    # Or infer it at startup from the JSON objects in this dataset column.
    json_schema_from_column: Optional[str] = None
    json_schema_infer_enums: bool = True  # False: inferred strings never become enums

    # Generate with vLLM instead of transformers' generate() (CUDA only; install
    # the vllm extra). Each rank runs one vLLM engine on its GPU and generates its
    # whole shard in batches. The settings mirror training.vllm_*.
    use_vllm: bool = False
    # Share of each GPU vLLM reserves for its weights and KV cache.
    vllm_gpu_memory_utilization: float = 0.9
    # GPUs per vLLM engine; must divide --num-gpus. Each group of this many ranks
    # shares one engine and one shard of the dataset.
    vllm_tensor_parallel_size: int = 1
    # Longest prompt plus completion vLLM accepts. None uses the model's maximum;
    # a smaller value shrinks the KV cache vLLM must fit at startup.
    vllm_max_model_length: Optional[int] = None

    def __post_init__(self):
        validate_structured_output_config(self)
        self._validate_vllm()
        validate_video_sampling(
            "inference", bool(self.video_columns), self.video_num_frames, self.video_fps
        )
        if self.tools_column and not self.messages_column:
            raise ValueError("inference.tools_column requires inference.messages_column")
        if self.messages_column:
            conflicts = [
                name
                for name in (
                    "user_prompt",
                    "image_columns",
                    "video_columns",
                    "json_schema",
                    "json_schema_from_column",
                )
                if getattr(self, name)
            ]
            if self.uses_api:
                conflicts.append("api_key" if self.api_key is not None else "api_key_env")
            if conflicts:
                raise ValueError(
                    f"inference.messages_column cannot be combined with {', '.join(conflicts)}; "
                    "tool-calling inference runs local text models on whole conversations"
                )
        self._validate_api_settings()

    def _validate_api_settings(self):
        if self.api_key is not None and self.api_key_env is not None:
            raise ValueError("set inference.api_key or inference.api_key_env, not both")
        if self.api_key_env is not None and not str(self.api_key_env).strip():
            raise ValueError("inference.api_key_env must name an environment variable")
        if not isinstance(self.api_auth_header, str) or not self.api_auth_header.strip():
            raise ValueError("inference.api_auth_header must be a non-empty header name")
        if not isinstance(self.api_auth_prefix, str):
            raise ValueError("inference.api_auth_prefix must be a string")
        if not isinstance(self.api_extra_headers, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.api_extra_headers.items()
        ):
            raise ValueError("inference.api_extra_headers must map header names to strings")
        if not isinstance(self.api_extra_body, dict):
            raise ValueError("inference.api_extra_body must be a mapping")
        if not self.api_timeout_seconds or self.api_timeout_seconds <= 0:
            raise ValueError("inference.api_timeout_seconds must be > 0")
        if not isinstance(self.api_max_retries, int) or self.api_max_retries < 0:
            raise ValueError("inference.api_max_retries must be an integer >= 0")
        if self.api_retry_backoff_seconds is None or self.api_retry_backoff_seconds < 0:
            raise ValueError("inference.api_retry_backoff_seconds must be >= 0")
        if not isinstance(self.api_concurrency, int) or self.api_concurrency < 1:
            raise ValueError("inference.api_concurrency must be an integer >= 1")
        if self.api_requests_per_minute is not None and (
            not isinstance(self.api_requests_per_minute, int) or self.api_requests_per_minute < 1
        ):
            raise ValueError("inference.api_requests_per_minute must be an integer >= 1 or null")
        if self.api_max_tokens_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError(
                "inference.api_max_tokens_field must be 'max_tokens' or 'max_completion_tokens'"
            )
        if self.max_rows is not None and (
            isinstance(self.max_rows, bool) or not isinstance(self.max_rows, int)
            or self.max_rows < 1
        ):
            raise ValueError("inference.max_rows must be an integer >= 1 or null")
        if not isinstance(self.shard_rows, int) or self.shard_rows < 0:
            raise ValueError("inference.shard_rows must be an integer >= 0")
        api_only = [
            name
            for name in ("messages_output_column", "progress_file")
            if getattr(self, name)
        ]
        if self.shard_rows:
            api_only.append("shard_rows")
        if api_only and not self.uses_api:
            raise ValueError(
                f"inference.{', '.join(api_only)} require API mode "
                "(model plus api_key or api_key_env)"
            )
        if self.uses_api and self.model_paths:
            raise ValueError(
                "API inference (model plus api_key/api_key_env) cannot be combined "
                "with model_paths"
            )

    @property
    def uses_api(self) -> bool:
        """True when inference calls a hosted API instead of loading a model."""
        return self.model is not None and (
            self.api_key is not None or self.api_key_env is not None
        )

    def _validate_vllm(self):
        if not 0 < float(self.vllm_gpu_memory_utilization) <= 1:
            raise ValueError(
                "inference.vllm_gpu_memory_utilization must be in (0, 1], "
                f"got {self.vllm_gpu_memory_utilization}"
            )
        if self.vllm_tensor_parallel_size < 1:
            raise ValueError("inference.vllm_tensor_parallel_size must be at least 1")
        if self.vllm_max_model_length is not None and self.vllm_max_model_length <= 0:
            raise ValueError("inference.vllm_max_model_length must be positive when set")
        if self.use_vllm and self.model is not None and self.api_key is not None:
            raise ValueError(
                "inference.use_vllm runs local models; remove api_key or use_vllm"
            )

    @property
    def split_mode(self) -> bool:
        """True when user_prompt is set, enabling system/user chat turns."""
        return bool(self.user_prompt)

    def to_dict(self) -> Dict[str, Any]:
        values = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        # Never serialize secrets into summaries or logs.
        values["api_key"] = "***" if self.api_key else None
        values["api_extra_headers"] = {key: "***" for key in self.api_extra_headers}
        return values


@dataclass
class EvaluationConfig:
    """Configuration for evaluation settings."""
    # Model configuration - either model_paths (for local models) or model (for API models)
    # model_paths: List of checkpoint paths for batch evaluation
    model_paths: Optional[List[str]] = None
    model: Optional[str] = None
    
    # API configuration
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    
    # Dataset configuration
    dataset_name: str = "cais/mmlu"
    dataset_subset: Optional[str] = None
    dataset_split: str = "test" 
    output_file: str = "outputs/evaluation_results.csv"
    system_prompt: str = ""
    
    # Dataset column configuration
    dataset_columns: List[str] = field(default_factory=lambda: ["question", "choices", "answer"])
    ground_truth_column: str = "answer"
    response_column: str = "response"
    checkpoint_column: str = "checkpoint"  # Column name for checkpoint identifier in multi-checkpoint evaluation
    
    # Prompt configuration
    prompt_template: Optional[str] = None
    
    # Multiple choice configuration
    choice_labels: List[str] = field(default_factory=lambda: ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
    
    # S3 connection settings (used when model_paths entries start with s3://)
    s3_region: Optional[str] = None
    s3_endpoint_url: Optional[str] = None

    # S3 result upload settings
    s3_upload_results: bool = False
    s3_bucket: str = ""
    s3_prefix: str = ""
    s3_uploader: str = "auto"

    # Generation parameters
    temperature: float = 1.0
    top_p: float = 0.9
    max_new_tokens: int = 10
    do_sample: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


@dataclass
class ExperimentConfig:
    """Main configuration class that combines all settings."""
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    wandb: WandbConfig
    s3: S3Config = field(default_factory=S3Config)
    reward_api: Optional[RewardAPIConfig] = None
    local_reward_function: Optional[LocalRewardFunctionConfig] = None

    def __post_init__(self):
        algorithm = (self.training.algorithm or "").lower()
        if self.data.messages_column and algorithm != "sft":
            raise ValueError("data.messages_column is supported only for text SFT")
        if algorithm == "custom" and not self.training.entrypoint:
            raise ValueError("training.algorithm=custom requires training.entrypoint")
        native = algorithm == "custom" or self.training.backend == "native"
        if self.training.backend == "native" and algorithm not in ("sft", "custom"):
            raise ValueError(
                f"training.backend=native supports sft and custom, not {algorithm!r}"
            )
        if native and self.training.deepspeed_config:
            raise ValueError(
                "The native engine (backend=native, custom) does not "
                "support DeepSpeed; unset training.deepspeed_config (torchrun DDP is used)"
            )
        if self.training.use_vllm:
            if algorithm not in ("grpo", "grpo_vlm", "gspo"):
                raise ValueError(
                    f"training.use_vllm supports grpo, grpo_vlm, and gspo, not {algorithm!r}"
                )
            if self.model.load_in_8bit:
                raise ValueError("training.use_vllm does not support model.load_in_8bit")
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Handle datasets configuration
        data_config = config_dict['data'].copy()
        if 'datasets' in data_config:
            data_config['datasets'] = [
                DatasetInfo(**ds) for ds in data_config['datasets']
            ]
        
        return cls(
            model=ModelConfig(**config_dict['model']),
            data=DataConfig(**data_config),
            training=TrainingConfig(**config_dict['training']),
            wandb=WandbConfig(**config_dict.get('wandb', {})),
            s3=S3Config(**config_dict.get('s3', {})),
            reward_api=(
                RewardAPIConfig(**config_dict['reward_api'])
                if config_dict.get('reward_api')
                else None
            ),
            local_reward_function=(
                LocalRewardFunctionConfig(**config_dict['local_reward_function'])
                if config_dict.get('local_reward_function')
                else None
            ),
        )
    
    @classmethod
    def load_inference_config(cls, config_path: str) -> 'InferenceConfig':
        """Load inference configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.inference_config_from_dict(config_dict)

    @classmethod
    def inference_config_from_dict(cls, config_dict: Dict[str, Any]) -> 'InferenceConfig':
        """Build and validate an inference configuration from a parsed recipe."""
        config = InferenceConfig(**config_dict['inference'])
        
        # Validate API configuration
        validate_api_config(config)
        
        return config
    
    @classmethod
    def load_eval_config(cls, config_path: str) -> 'EvaluationConfig':
        """Load evaluation configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        config = EvaluationConfig(**config_dict['evaluation'])
        
        # Validate API configuration
        validate_api_config(config)
        
        return config
    
    def to_yaml(self, output_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            'model': self.model.to_dict(),
            'data': self.data.to_dict(),
            'training': self.training.to_dict(),
            'wandb': self.wandb.to_dict(),
            's3': self.s3.to_dict(),
            'reward_api': self.reward_api.to_dict() if self.reward_api else None,
            'local_reward_function': (
                self.local_reward_function.to_dict()
                if self.local_reward_function
                else None
            ),
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
