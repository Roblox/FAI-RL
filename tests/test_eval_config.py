"""fai-rl-eval runs the inference pipeline with an EvaluationConfig, so that config needs every inference setting."""

import dataclasses
import sys
from pathlib import Path

import pytest
import torch
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference.inference as inference
from core.config import EvaluationConfig, ExperimentConfig, InferenceConfig
from evaluations import eval as evaluation

RECIPES = sorted((REPO_ROOT / "recipes" / "evaluation").rglob("*.yaml"))
LOCAL_RECIPES = [path for path in RECIPES if "<YOUR_API_KEY>" not in path.read_text()]
API_RECIPES = [path for path in RECIPES if "<YOUR_API_KEY>" in path.read_text()]

# What EvaluationConfig() gave before it became a subclass of InferenceConfig.
EVALUATION_DEFAULTS = {
    "model_paths": None,
    "model": None,
    "api_endpoint": None,
    "api_key": None,
    "dataset_name": "cais/mmlu",
    "dataset_subset": None,
    "dataset_split": "test",
    "output_file": "outputs/evaluation_results.csv",
    "system_prompt": "",
    "dataset_columns": ["question", "choices", "answer"],
    "ground_truth_column": "answer",
    "response_column": "response",
    "checkpoint_column": "checkpoint",
    "prompt_template": None,
    "choice_labels": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
    "s3_region": None,
    "s3_endpoint_url": None,
    "s3_upload_results": False,
    "s3_bucket": "",
    "s3_prefix": "",
    "s3_uploader": "auto",
    "temperature": 1.0,
    "top_p": 0.9,
    "max_new_tokens": 10,
    "do_sample": False,
}


def test_evaluation_config_has_every_inference_setting():
    inference_settings = {f.name for f in dataclasses.fields(InferenceConfig)}
    evaluation_settings = {f.name for f in dataclasses.fields(EvaluationConfig)}
    assert inference_settings - evaluation_settings == set()
    # Properties the pipeline reads, too.
    config = EvaluationConfig(model_paths=["models/run/checkpoint-100"])
    assert config.use_vllm is False
    assert config.split_mode is False
    assert config.uses_api is False


def test_evaluation_keeps_its_own_defaults():
    config = EvaluationConfig()
    assert {name: getattr(config, name) for name in EVALUATION_DEFAULTS} == EVALUATION_DEFAULTS


def test_evaluation_summary_does_not_carry_the_api_key():
    config = EvaluationConfig(model="some-model", api_key="secret-key")
    assert config.to_dict()["api_key"] == "***"


def test_max_rows_is_refused_before_anything_runs():
    # A limit smaller than the split would leave fewer predictions than ground truths.
    with pytest.raises(ValueError, match="evaluation.max_rows"):
        EvaluationConfig(model_paths=["models/run/checkpoint-100"], max_rows=1)


@pytest.mark.parametrize("recipe", API_RECIPES, ids=lambda path: path.stem)
def test_api_recipe_loads_once_endpoint_and_key_are_filled_in(recipe):
    config = evaluation.load_eval_recipe_with_overrides(
        str(recipe),
        ["evaluation.api_endpoint=http://127.0.0.1:9/v1/chat/completions", "evaluation.api_key=secret-key"],
    )
    assert config.uses_api is True
    assert config.use_vllm is False
    assert config.to_dict()["api_key"] == "***"


@pytest.mark.parametrize("recipe", LOCAL_RECIPES, ids=lambda path: path.stem)
def test_shipped_recipe_runs_through_the_inference_pipeline(recipe, monkeypatch, tmp_path):
    """The recipe as shipped, through the real inference loop, with a model that always gives the same reply."""
    questions = [
        {"question": "2 + 2?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"},
        {"question": "1 + 3?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"},
    ]
    config = ExperimentConfig.load_eval_config(str(recipe))
    config.output_file = str(tmp_path / "results.csv")
    if config.dataset_name == "openai/gsm8k":
        questions = [{"question": q["question"], "answer": "#### 4"} for q in questions]

    monkeypatch.setattr(inference, "load_raw_dataset", lambda config: Dataset.from_list(questions))
    monkeypatch.setattr(inference, "load_model_and_tokenizer", lambda config: (object(), object()))
    monkeypatch.setattr(inference, "generate_response", lambda *args, **kwargs: ('{"answer": "4"}', 1.0))
    if not torch.backends.mps.is_available():
        # torch.mps.empty_cache exists on installs without MPS and raises there; the cleanup after
        # each checkpoint calls it on CPU-only machines until #150 is merged.
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)

    results = evaluation.run_inference_for_evaluation(config)

    models = config.model_paths or [config.model]  # the vanilla recipes name a Hub model instead
    assert len(results) == len(questions) * len(models)
    assert set(results[config.response_column]) == {'{"answer": "4"}'}
