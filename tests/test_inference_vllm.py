"""vLLM generation for local inference (inference.use_vllm)."""

import json
import math
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference.inference as inference_module
import inference.vllm_inference as vllm_module
from core.config import InferenceConfig

SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["allow", "block"]}},
    "required": ["decision"],
    "additionalProperties": False,
}


def _completion(text, token_logprobs):
    return SimpleNamespace(
        text=text,
        token_ids=list(range(len(token_logprobs))),
        cumulative_logprob=sum(token_logprobs),
    )


# --- config ---------------------------------------------------------------


def test_inference_uses_transformers_by_default():
    config = InferenceConfig()
    assert config.use_vllm is False
    assert (config.vllm_gpu_memory_utilization, config.vllm_tensor_parallel_size) == (0.9, 1)
    assert config.vllm_max_model_length is None


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"vllm_gpu_memory_utilization": 0}, "vllm_gpu_memory_utilization"),
        ({"vllm_gpu_memory_utilization": 1.5}, "vllm_gpu_memory_utilization"),
        ({"vllm_tensor_parallel_size": 0}, "vllm_tensor_parallel_size"),
        ({"vllm_max_model_length": 0}, "vllm_max_model_length"),
        ({"use_vllm": True, "model": "gpt", "api_key": "k"}, "api_key"),
    ],
)
def test_config_rejects_invalid_vllm_settings(overrides, error):
    with pytest.raises(ValueError, match=error):
        InferenceConfig(**overrides)


def test_example_recipe_loads_and_overrides_apply():
    recipe = REPO_ROOT / "recipes/inference/qwen3_4b_vllm.yaml"
    args = SimpleNamespace(recipe=str(recipe), overrides=["inference.vllm_tensor_parallel_size=2"])
    config = inference_module.load_inference_recipe_with_overrides(args)
    assert config.use_vllm is True
    assert config.vllm_tensor_parallel_size == 2
    assert Path(REPO_ROOT, config.dataset_name).exists()


# --- engine and sampling --------------------------------------------------


@pytest.mark.parametrize(
    ("rank", "world_size", "tp", "expected"),
    [
        (0, 1, 1, (0, 1, True)),
        (0, 1, 2, (0, 1, True)),  # a single process runs its own TP workers
        (5, 8, 1, (5, 8, True)),
        (2, 8, 2, (1, 4, True)),
        (3, 8, 2, (1, 4, False)),
    ],
)
def test_dp_layout_shards_by_tensor_parallel_group(rank, world_size, tp, expected):
    assert vllm_module.dp_layout(rank, world_size, tp) == expected


def test_dp_layout_rejects_tensor_parallel_size_not_dividing_workers():
    with pytest.raises(ValueError, match="must divide"):
        vllm_module.dp_layout(0, 4, 3)


def test_single_process_engine_runs_on_its_own():
    config = InferenceConfig(vllm_gpu_memory_utilization=0.8, vllm_max_model_length=4096)
    kwargs = vllm_module.engine_kwargs("model-dir", config, rank=0, world_size=1)
    assert kwargs["model"] == "model-dir"
    assert kwargs["gpu_memory_utilization"] == 0.8
    assert kwargs["max_model_len"] == 4096
    assert kwargs["logprobs_mode"] == "processed_logprobs"
    assert kwargs["structured_outputs_config"] == {
        "backend": "xgrammar",
        "disable_any_whitespace": True,
    }
    assert "distributed_executor_backend" not in kwargs


def test_distributed_engine_joins_the_launcher_process_group():
    config = InferenceConfig(vllm_tensor_parallel_size=2)
    kwargs = vllm_module.engine_kwargs("model-dir", config, rank=5, world_size=8)
    assert kwargs["distributed_executor_backend"] == "external_launcher"
    assert kwargs["tensor_parallel_size"] == 2
    assert kwargs["seed"] == 2  # ranks 4 and 5 share one engine


def test_sampling_matches_generate_defaults():
    config = InferenceConfig(temperature=0.7, top_p=0.8, max_new_tokens=64, do_sample=True)

    kwargs = vllm_module.sampling_kwargs(config, {"repetition_penalty": 1.05, "temperature": 0.6})
    assert kwargs == {
        "repetition_penalty": 1.05,
        "top_k": 50,
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": 64,
        "logprobs": 0,
    }

    assert vllm_module.sampling_kwargs(config, {"top_k": 20})["top_k"] == 20


def test_greedy_sampling_ignores_sampling_only_defaults():
    config = InferenceConfig(temperature=0.7, top_p=0.8, max_new_tokens=8, do_sample=False)
    kwargs = vllm_module.sampling_kwargs(
        config, {"top_k": 20, "min_p": 0.1, "repetition_penalty": 1.1}
    )
    assert kwargs == {"repetition_penalty": 1.1, "temperature": 0.0, "max_tokens": 8, "logprobs": 0}


def test_structured_outputs_use_json_schema_without_thinking():
    assert vllm_module.structured_outputs_kwargs(SCHEMA, thinking=False) == {"json": SCHEMA}


def test_thinking_structural_tag_allows_text_then_only_schema_json(tiny_lm):
    xgr = pytest.importorskip("xgrammar")
    _, tokenizer = tiny_lm
    tag = vllm_module.structured_outputs_kwargs(SCHEMA, thinking=True)["structural_tag"]

    # vLLM's xgrammar backend compiles the new structural-tag format from the JSON string.
    assert "structures" not in json.loads(tag)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer))
    compiled = compiler.compile_structural_tag(tag)
    assert xgr.GrammarMatcher(compiled).accept_string('hmm</think>{"decision": "allow"}')
    assert not xgr.GrammarMatcher(compiled).accept_string('hmm</think>{"decision": "maybe"}')


def test_confidence_is_geometric_mean_token_probability():
    confidence = vllm_module.completion_confidence(
        _completion("ab", [math.log(0.9), math.log(0.8)])
    )
    assert confidence == pytest.approx(math.sqrt(0.9 * 0.8))
    assert vllm_module.completion_confidence(_completion("", [])) == 0.0
    no_logprobs = SimpleNamespace(text="a", token_ids=[1], cumulative_logprob=None)
    assert vllm_module.completion_confidence(no_logprobs) is None


# --- prompts --------------------------------------------------------------


def test_text_prompts_tokenize_like_generate_response(tiny_lm):
    _, tokenizer = tiny_lm
    messages = [
        {"role": "system", "content": "Reply with A or B."},
        {"role": "user", "content": "Which game has the higher score?"},
    ]

    chat = vllm_module.text_prompt(tokenizer, {}, messages=messages)
    expected = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    assert chat == {"prompt_token_ids": list(expected)}

    flat = vllm_module.text_prompt(tokenizer, {}, prompt="What is two plus two?")
    assert flat == {"prompt_token_ids": tokenizer("What is two plus two?")["input_ids"]}


def test_text_prompt_passes_tools_and_template_kwargs():
    calls = {}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.update(kwargs)
            return "rendered"

        def __call__(self, text, add_special_tokens=True):
            assert (text, add_special_tokens) == ("rendered", False)
            return {"input_ids": [1, 2]}

    tool = {"type": "function", "function": {"name": "f"}}
    prompt = vllm_module.text_prompt(
        Tokenizer(),
        {"enable_thinking": False},
        messages=[{"role": "user", "content": "x"}],
        tools=[tool],
    )
    assert prompt == {"prompt_token_ids": [1, 2]}
    assert calls == {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": False,
        "tools": [tool],
    }


def test_vlm_prompt_carries_images_and_presampled_video_frames():
    prompt = vllm_module.vlm_prompt(
        "<image><video>Describe.",
        ["img"],
        videos=["frames-a", "frames-b"],
        video_metadata=[{"fps": 2.0, "frames_indices": [0, 4]}, None],
    )
    assert prompt == {
        "prompt": "<image><video>Describe.",
        "multi_modal_data": {
            "image": ["img"],
            "video": [
                ("frames-a", {"fps": 2.0, "frames_indices": [0, 4], "do_sample_frames": False}),
                "frames-b",
            ],
        },
    }
    assert vllm_module.vlm_prompt("Hi", []) == {"prompt": "Hi"}


# --- engine wrapper -------------------------------------------------------


@pytest.fixture
def fake_vllm(monkeypatch):
    """A stand-in vllm package whose engine rejects prompts marked bad."""
    module = types.ModuleType("vllm")
    sampling_module = types.ModuleType("vllm.sampling_params")
    engines = []

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StructuredOutputsParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class LLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            self.model_config = SimpleNamespace(get_diff_sampling_param=lambda: {"top_k": 20})
            engines.append(self)

        def generate(self, prompts, params, use_tqdm):
            self.calls.append((prompts, params))
            if any(p.get("bad") for p in prompts):
                raise ValueError("prompt is longer than the maximum model length")
            return [
                SimpleNamespace(
                    outputs=[_completion(f"out-{p['prompt_token_ids'][0]}", [math.log(0.5)])]
                )
                for p in prompts
            ]

    module.LLM, module.SamplingParams = LLM, SamplingParams
    sampling_module.StructuredOutputsParams = StructuredOutputsParams
    module.sampling_params = sampling_module
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling_module)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    return engines


def test_generator_batches_rows_and_isolates_a_bad_one(fake_vllm):
    generator = vllm_module.VllmGenerator(
        "model-dir", InferenceConfig(do_sample=True), rank=0, world_size=1
    )
    llm = fake_vllm[0]
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ

    outputs = generator.generate([{"prompt_token_ids": [1]}, {"prompt_token_ids": [2]}])
    assert outputs == [("out-1", 0.5), ("out-2", 0.5)]
    assert len(llm.calls) == 1
    assert llm.calls[0][1].kwargs["top_k"] == 20  # the model's generation_config default

    outputs = generator.generate(
        [{"prompt_token_ids": [3]}, {"prompt_token_ids": [4], "bad": True}], SCHEMA
    )
    assert outputs[0] == ("out-3", 0.5)
    assert isinstance(outputs[1], ValueError)
    assert len(llm.calls) == 4  # the failed batch, then each row alone
    assert llm.calls[-1][1].kwargs["structured_outputs"].kwargs == {"json": SCHEMA}

    assert generator.generate([]) == []


def test_distributed_generator_runs_the_engine_in_process(fake_vllm):
    vllm_module.VllmGenerator("model-dir", InferenceConfig(), rank=1, world_size=2)
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert fake_vllm[0].kwargs["distributed_executor_backend"] == "external_launcher"


# --- run_inference --------------------------------------------------------


class _FakeGenerator:
    """Answers each row with a canned response; a None answer raises for that row."""

    instances = []

    def __init__(self, model, config, rank=0, world_size=1):
        self.model, self.rank, self.world_size = model, rank, world_size
        self.calls, self.closed = [], False
        _FakeGenerator.instances.append(self)

    def generate(self, prompts, json_schema=None, thinking=False):
        self.calls.append((prompts, json_schema, thinking))
        answers = []
        for prompt in prompts:
            answer = self.answers.get(tuple(prompt["prompt_token_ids"]))
            answers.append(RuntimeError("CUDA error") if answer is None else (answer, 0.25))
        return answers

    def close(self):
        self.closed = True


@pytest.fixture
def vllm_run(monkeypatch, tmp_path, tiny_lm):
    """run_inference with use_vllm on a fake engine and the tiny tokenizer."""
    _, tokenizer = tiny_lm
    _FakeGenerator.instances = []
    prepared = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inference_module, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(
        inference_module,
        "_shared_vllm_model",
        lambda config, is_vlm, work_dir, local_rank, world_size: prepared.append(config.model_path)
        or "model-dir",
    )
    monkeypatch.setattr(
        inference_module, "_load_prompt_renderer", lambda _config, _source, _is_vlm: tokenizer
    )
    monkeypatch.setattr(vllm_module, "VllmGenerator", _FakeGenerator)
    monkeypatch.setattr(
        inference_module,
        "load_model_and_tokenizer",
        lambda _c: pytest.fail("the vLLM path must not load a transformers model"),
    )

    def run(rows, answers, **overrides):
        def ids(prompt):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
            )
            return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])

        _FakeGenerator.answers = {ids(prompt): answer for prompt, answer in answers.items()}
        monkeypatch.setattr(inference_module, "load_raw_dataset", lambda _c: rows)
        config = InferenceConfig(
            model_paths=["s3://bucket/run/checkpoint-10"],
            output_file="r.csv",
            dataset_columns=["prompt"],
            user_prompt="{prompt}",
            use_vllm=True,
            **overrides,
        )
        inference_module.run_inference(config)
        return pd.read_csv("r.csv", keep_default_na=False), prepared

    return run


def test_run_inference_generates_all_rows_with_one_engine(vllm_run):
    rows = [{"prompt": "Say hello."}, {"prompt": "What is two plus two?"}, {"prompt": "boom"}]
    result, prepared = vllm_run(
        rows, {"Say hello.": "hello world", "What is two plus two?": "four", "boom": None}
    )

    assert prepared == ["s3://bucket/run/checkpoint-10"]
    (generator,) = _FakeGenerator.instances
    assert generator.model == "model-dir" and generator.closed
    assert len(generator.calls) == 1 and len(generator.calls[0][0]) == 3
    # A row whose generation failed is dropped, as in the transformers path.
    assert result["prompt"].tolist() == ["Say hello.", "What is two plus two?"]
    assert result["response"].tolist() == ["hello world", "four"]
    assert result["confidence"].tolist() == [0.25, 0.25]


def test_run_inference_with_schema_flags_failed_rows(vllm_run):
    rows = [{"prompt": "ok"}, {"prompt": "bad"}, {"prompt": "boom"}]
    result, _ = vllm_run(
        rows,
        {"ok": '{"decision": "allow"}', "bad": '{"decision": "maybe"}', "boom": None},
        json_schema=SCHEMA,
    )

    (generator,) = _FakeGenerator.instances
    assert generator.calls[0][1:] == (SCHEMA, False)
    assert result["__parse_ok"].tolist() == [True, False, False]
    prefixes = [error.split(":")[0] for error in result["__schema_error"]]
    assert prefixes == ["", "decision", "generation failed"]


def test_run_inference_falls_back_to_transformers_without_cuda(monkeypatch, tmp_path):
    loaded = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inference_module, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(inference_module, "load_raw_dataset", lambda _c: [{"prompt": "x"}])
    monkeypatch.setattr(
        inference_module, "load_model_and_tokenizer", lambda c: loaded.append(c) or (None, None)
    )
    monkeypatch.setattr(inference_module, "generate_response", lambda *a, **k: ("y", 0.5))

    config = InferenceConfig(
        model_paths=["c"],
        output_file="r.csv",
        dataset_columns=["prompt"],
        system_prompt="{prompt}",
        use_vllm=True,
    )
    inference_module.run_inference(config)

    assert len(loaded) == 1 and config.use_vllm is False


def test_tensor_parallel_followers_return_no_rows(monkeypatch, tiny_lm):
    _, tokenizer = tiny_lm
    _FakeGenerator.instances = []
    _FakeGenerator.answers = {
        tuple(tokenizer(str(i))["input_ids"]): f"answer-{i}" for i in range(7)
    }
    barriers = []
    monkeypatch.setattr(inference_module, "_distributed_barrier", barriers.append)
    monkeypatch.setattr(inference_module, "_shared_vllm_model", lambda *_a: "model-dir")
    monkeypatch.setattr(inference_module, "_load_prompt_renderer", lambda *_a: tokenizer)
    monkeypatch.setattr(vllm_module, "VllmGenerator", _FakeGenerator)
    rows = [{"prompt": str(i)} for i in range(7)]
    config = InferenceConfig(
        model_paths=["c"],
        dataset_columns=["prompt"],
        system_prompt="{prompt}",
        use_vllm=True,
        vllm_tensor_parallel_size=2,
    )

    def run(rank):
        monkeypatch.setenv("WORLD_SIZE", "4")
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        return inference_module._run_vllm_checkpoint(
            config,
            rows,
            checkpoint_idx=0,
            checkpoint_name="c",
            is_vlm=False,
            is_multi_checkpoint=False,
            run_id="run",
        )

    leader, follower = run(2), run(3)
    # Ranks 2 and 3 are one engine on shard 1 of 2: dataset rows 1, 3, 5.
    for generator in _FakeGenerator.instances:
        prompts = generator.calls[0][0]
        assert [tokenizer.decode(p["prompt_token_ids"]) for p in prompts] == ["1", "3", "5"]
    assert [row["response"] for row in leader] == ["answer-1", "answer-3", "answer-5"]
    assert [row["__fai_rl_result_order"] for row in leader] == [1, 3, 5]
    assert follower == []
    assert barriers == [4, 4]


# --- model preparation ----------------------------------------------------


class _SavableModel:
    def __init__(self, saved):
        self.saved = saved

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        self.saved.append(path)


def test_hub_models_load_directly(tmp_path):
    config = InferenceConfig(model="Qwen/Qwen3-4B")
    assert inference_module._prepare_vllm_model(config, False, str(tmp_path)) == "Qwen/Qwen3-4B"


def test_local_adapter_is_merged_without_touching_the_original(monkeypatch, tmp_path):
    adapter = tmp_path / "checkpoint-10"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    calls = []

    def fake_merge(**kwargs):
        calls.append(kwargs)
        os.makedirs(kwargs["output_dir"], exist_ok=True)

    monkeypatch.setattr(inference_module, "merge_adapter", fake_merge)
    config = InferenceConfig(model_paths=[str(adapter)], s3_endpoint_url="https://minio.local")
    config.model_path = str(adapter)
    work_dir = tmp_path / "work"

    merged = inference_module._prepare_vllm_model(config, False, str(work_dir))

    assert merged == str(work_dir / "merged")
    assert len(calls) == 1
    assert calls[0]["adapter_path"] == str(adapter)
    assert calls[0]["output_dir"] == merged
    assert calls[0]["model_load_kwargs"] == inference_module._build_model_load_kwargs()
    assert calls[0]["s3_endpoint_url"] == "https://minio.local"
    assert calls[0]["work_dir"] == str(work_dir)
    assert config.model_path == str(adapter)
    assert (adapter / "adapter_config.json").exists()


def test_s3_adapter_is_downloaded_merged_and_the_download_removed(monkeypatch, tmp_path):
    import utils.s3_utils

    def download(s3_uri, local_dir, **_kwargs):
        Path(local_dir, "adapter_config.json").write_text("{}")

    monkeypatch.setattr(utils.s3_utils, "download_directory_from_s3", download)
    monkeypatch.setattr(inference_module, "merge_adapter", lambda **_kwargs: None)
    config = InferenceConfig(model_paths=["s3://bucket/run/checkpoint-10"])
    config.model_path = "s3://bucket/run/checkpoint-10"

    merged = inference_module._prepare_vllm_model(config, False, str(tmp_path))

    assert merged == str(tmp_path / "merged")
    assert not (tmp_path / "download").exists()


def test_s3_full_checkpoint_loads_from_the_download(monkeypatch, tmp_path):
    import utils.s3_utils

    monkeypatch.setattr(
        utils.s3_utils,
        "download_directory_from_s3",
        lambda s3_uri, local_dir, **_k: Path(local_dir, "config.json").write_text("{}"),
    )
    config = InferenceConfig(model_paths=["s3://bucket/run/checkpoint-10"])
    config.model_path = "s3://bucket/run/checkpoint-10"

    assert inference_module._prepare_vllm_model(config, False, str(tmp_path)) == str(
        tmp_path / "download"
    )


def test_model_is_prepared_once_per_node(monkeypatch, tmp_path):
    prepared, barriers = [], []
    monkeypatch.setattr(
        inference_module,
        "_prepare_vllm_model",
        lambda *_a: prepared.append(1) or str(tmp_path / "merged"),
    )
    monkeypatch.setattr(inference_module, "_distributed_barrier", barriers.append)
    config = InferenceConfig()
    work_dir = str(tmp_path / "work")

    leader = inference_module._shared_vllm_model(
        config, False, work_dir, local_rank=0, world_size=2
    )
    follower = inference_module._shared_vllm_model(
        config, False, work_dir, local_rank=1, world_size=2
    )

    assert leader == follower == str(tmp_path / "merged")
    assert prepared == [1] and barriers == [2, 2]
