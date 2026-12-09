"""vLLM generation for local inference (``inference.use_vllm``; ``pip install 'FAI-RL[vllm]'``).

Each rank runs one vLLM engine on its GPU and generates its shard of the
dataset in batches, instead of calling transformers' ``generate()`` row by row.
Prompts, sampling, structured output, and confidence follow the transformers
path so both backends write the same columns.
"""

from __future__ import annotations

import gc
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from utils.structured_output import thinking_json_structural_tag

# Rows handed to one LLM.generate() call. Bounds the fetched images and videos
# held in memory; vLLM still schedules the rows of a call in parallel.
VLLM_CHUNK_ROWS = 1024

# transformers' generate() samples with top_k=50 unless the model's
# generation_config sets its own.
HF_DEFAULT_TOP_K = 50
# Model generation_config defaults that generate() applies on top of the
# recipe's temperature, top_p, and max_new_tokens.
_MODEL_SAMPLING_DEFAULTS = ("repetition_penalty", "top_k", "min_p")
_SAMPLING_ONLY = ("top_k", "min_p")

Generation = Union[Tuple[str, Optional[float]], Exception]


def dp_layout(rank: int, world_size: int, tensor_parallel_size: int) -> Tuple[int, int, bool]:
    """Return ``(shard, num_shards, keeps_results)`` for this rank.

    Each group of ``tensor_parallel_size`` consecutive ranks shares one engine
    and one shard of the dataset; only the group's first rank keeps the rows.
    A single process runs its tensor-parallel workers itself.
    """
    if world_size <= 1:
        return 0, 1, True
    if world_size % tensor_parallel_size:
        raise ValueError(
            f"inference.vllm_tensor_parallel_size ({tensor_parallel_size}) must divide "
            f"the number of GPU workers ({world_size})"
        )
    return (
        rank // tensor_parallel_size,
        world_size // tensor_parallel_size,
        rank % tensor_parallel_size == 0,
    )


def engine_kwargs(model: str, config, rank: int, world_size: int) -> Dict[str, Any]:
    """``vllm.LLM`` arguments for this rank."""
    tensor_parallel_size = config.vllm_tensor_parallel_size
    kwargs: Dict[str, Any] = {
        "model": model,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": float(config.vllm_gpu_memory_utilization),
        "max_model_len": config.vllm_max_model_length,
        # generate()'s scores, which the confidence column averages, come after
        # temperature and top-p.
        "logprobs_mode": "processed_logprobs",
        # The transformers path compiles json_schema with xgrammar and no
        # optional whitespace.
        "structured_outputs_config": {"backend": "xgrammar", "disable_any_whitespace": True},
    }
    if getattr(config, "trust_remote_code", False):
        kwargs["trust_remote_code"] = True
    if world_size > 1:
        # Join the torchrun / Ray Train process group, as TRL's colocated GRPO
        # rollouts do: each tensor-parallel group is one engine, and the groups
        # generate independently.
        kwargs["distributed_executor_backend"] = "external_launcher"
        # Ranks of one tensor-parallel group must sample identically.
        kwargs["seed"] = rank // tensor_parallel_size
    return kwargs


def sampling_kwargs(config, model_defaults: Dict[str, Any]) -> Dict[str, Any]:
    """``vllm.SamplingParams`` arguments matching what generate() samples with."""
    kwargs = {
        key: model_defaults[key]
        for key in _MODEL_SAMPLING_DEFAULTS
        if model_defaults.get(key) is not None
    }
    if config.do_sample:
        kwargs.setdefault("top_k", HF_DEFAULT_TOP_K)
        kwargs["temperature"] = float(config.temperature)
        kwargs["top_p"] = float(config.top_p)
    else:
        # Greedy decoding: generate() ignores temperature, top_p, top_k, and min_p.
        for key in _SAMPLING_ONLY:
            kwargs.pop(key, None)
        kwargs["temperature"] = 0.0
    kwargs["max_tokens"] = int(config.max_new_tokens)
    # The sampled token's logprob, for the confidence column.
    kwargs["logprobs"] = 0
    return kwargs


def structured_outputs_kwargs(json_schema: Dict[str, Any], thinking: bool) -> Dict[str, Any]:
    """``vllm.sampling_params.StructuredOutputsParams`` arguments for json_schema."""
    if not thinking:
        return {"json": json_schema}
    return {"structural_tag": thinking_json_structural_tag(json_schema).model_dump_json()}


def completion_confidence(completion) -> Optional[float]:
    """Geometric mean probability of the generated tokens, as the transformers path reports it."""
    num_tokens = len(completion.token_ids)
    if num_tokens == 0:
        return 0.0
    if completion.cumulative_logprob is None:
        return None
    mean_logprob = completion.cumulative_logprob / num_tokens
    if math.isnan(mean_logprob):
        return None
    return min(max(math.exp(mean_logprob), 0.0), 1.0)


def text_prompt(
    tokenizer,
    chat_template_kwargs: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]] = None,
    prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, List[int]]:
    """A text row's token ids, tokenized exactly as generate_response() tokenizes it."""
    if messages is None:
        return {"prompt_token_ids": list(tokenizer(prompt)["input_ids"])}
    kwargs = dict(chat_template_kwargs)
    if tools:
        kwargs["tools"] = tools
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **kwargs
    )
    # The chat template already rendered the special tokens.
    return {"prompt_token_ids": list(tokenizer(text, add_special_tokens=False)["input_ids"])}


def vlm_prompt(
    text: str,
    images: Sequence[Any],
    videos: Sequence[Any] = (),
    video_metadata: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """A multimodal row: the rendered chat text plus its images and sampled video frames."""
    multi_modal_data: Dict[str, Any] = {}
    if images:
        multi_modal_data["image"] = list(images)
    if videos:
        metadata = list(video_metadata or [None] * len(videos))
        # The frames are already sampled; metadata keeps their real timestamps.
        multi_modal_data["video"] = [
            (frames, {**meta, "do_sample_frames": False}) if meta else frames
            for frames, meta in zip(videos, metadata)
        ]
    row: Dict[str, Any] = {"prompt": text}
    if multi_modal_data:
        row["multi_modal_data"] = multi_modal_data
    return row


def _generation(output) -> Tuple[str, Optional[float]]:
    completion = output.outputs[0]
    return completion.text, completion_confidence(completion)


class VllmGenerator:
    """One vLLM engine for this rank, built once per checkpoint."""

    def __init__(self, model: str, config, rank: int = 0, world_size: int = 1):
        if world_size > 1:
            # external_launcher runs the engine inside this process.
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM

        self.llm = LLM(**engine_kwargs(model, config, rank, world_size))
        self._sampling = sampling_kwargs(config, self.llm.model_config.get_diff_sampling_param())

    def _sampling_params(self, json_schema, thinking):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        kwargs = dict(self._sampling)
        if json_schema is not None:
            kwargs["structured_outputs"] = StructuredOutputsParams(
                **structured_outputs_kwargs(json_schema, thinking)
            )
        return SamplingParams(**kwargs)

    def generate(
        self,
        prompts: Sequence[Dict[str, Any]],
        json_schema: Optional[Dict[str, Any]] = None,
        thinking: bool = False,
    ) -> List[Generation]:
        """Return ``(text, confidence)`` per prompt, or the exception that row raised."""
        if not prompts:
            return []
        params = self._sampling_params(json_schema, thinking)
        try:
            return [
                _generation(o) for o in self.llm.generate(list(prompts), params, use_tqdm=False)
            ]
        except Exception as e:
            if len(prompts) == 1:
                return [e]
            # vLLM rejects the whole batch when one row is invalid (for example a
            # prompt longer than vllm_max_model_length); retry row by row so
            # only that row fails, as in the transformers path.
            print(f"vLLM batch of {len(prompts)} rows failed ({e}); retrying row by row")
            return [self._generate_one(prompt, params) for prompt in prompts]

    def _generate_one(self, prompt, params) -> Generation:
        try:
            (output,) = self.llm.generate([prompt], params, use_tqdm=False)
            return _generation(output)
        except Exception as e:
            return e

    def close(self) -> None:
        """Free the engine's GPU memory so the next checkpoint can load."""
        llm, self.llm = self.llm, None
        del llm
        gc.collect()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except ImportError:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
