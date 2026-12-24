"""fai-rl-eval finishes, and says so to the shell, after the scores are saved."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference.inference as inference
from core.config import EvaluationConfig
from evaluations import eval as evaluation

QUESTIONS = pd.DataFrame(
    {
        "question": ["2 + 2?", "3 + 3?"],
        "answer": ["2 + 2 = 4\n#### 4", "3 + 3 = 6\n#### 6"],
    }
)
# checkpoint-100 gets neither right, checkpoint-200 one of two, checkpoint-300 both.
RESPONSES = {
    "models/run/checkpoint-100": ['{"answer": "5"}', '{"answer": "7"}'],
    "models/run/checkpoint-200": ['{"answer": "4"}', '{"answer": "7"}'],
    "models/run/checkpoint-300": ['{"answer": "4"}', '{"answer": "6"}'],
}
ACCURACY = {
    "models/run/checkpoint-100": 0.0,
    "models/run/checkpoint-200": 0.5,
    "models/run/checkpoint-300": 1.0,
}


def _stub_pipeline(monkeypatch, tmp_path, checkpoints):
    """Replace inference by a results CSV written the way inference writes it."""
    output_file = str(tmp_path / "results.csv")
    config = SimpleNamespace(
        dataset_name="openai/gsm8k",
        dataset_subset="main",
        dataset_split="test",
        dataset_columns=["question"],
        ground_truth_column="answer",
        response_column="response",
        checkpoint_column="checkpoint",
        choice_labels=None,
        system_prompt="",
        output_file=output_file,
    )

    def write_results(config, debug):
        rows = []
        for checkpoint in checkpoints:
            for question, response in zip(QUESTIONS["question"], RESPONSES[checkpoint]):
                row = {"question": question}
                if len(checkpoints) > 1:  # inference adds the column only for several checkpoints
                    row["checkpoint"] = checkpoint
                rows.append({**row, "response": response})
        pd.DataFrame(rows).to_csv(output_file, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    monkeypatch.setattr(evaluation, "load_eval_recipe_with_overrides", lambda *args: config)
    monkeypatch.setattr(evaluation, "load_evaluation_dataset", lambda *args: QUESTIONS)
    monkeypatch.setattr(evaluation, "run_inference", write_results)


def test_multi_checkpoint_evaluation_finishes_with_per_checkpoint_metrics(monkeypatch, tmp_path, capsys):
    _stub_pipeline(monkeypatch, tmp_path, list(RESPONSES))
    results = evaluation.run_comprehensive_evaluation("recipe.yaml")

    accuracy = {name: metrics["overall_accuracy"] for name, metrics in results["metrics"].items()}
    assert accuracy == ACCURACY
    summary = json.loads((tmp_path / "results-eval-summary.json").read_text())
    assert summary["metrics"] == results["metrics"]

    # The closing lines give each checkpoint's own accuracy under its name.
    closing = capsys.readouterr().out.split("EVALUATION COMPLETED SUCCESSFULLY")[1].splitlines()
    for name, expected in ACCURACY.items():
        assert closing[closing.index(f"{name}:") + 1] == f"Overall Accuracy: {expected:.4f}"


@pytest.mark.parametrize("checkpoints", [["models/run/checkpoint-200"], list(RESPONSES)])
def test_main_returns_a_success_status_for_the_console_script(monkeypatch, tmp_path, checkpoints):
    _stub_pipeline(monkeypatch, tmp_path, checkpoints)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["fai-rl-eval", "--recipe", "recipe.yaml"])
    # The installed script is `sys.exit(main())`: anything but 0 or None is a failure status.
    assert evaluation.main() in (0, None)


def test_checkpoint_that_fails_every_generation_fails_the_comparison(monkeypatch, tmp_path, capsys):
    """Inference skips a row whose generation raises: a checkpoint that loses every row must not just vanish."""
    checkpoints = list(RESPONSES)
    broken = checkpoints[1]
    config = EvaluationConfig(
        model_paths=checkpoints,
        dataset_name="openai/gsm8k",
        dataset_subset="main",
        dataset_columns=["question", "answer"],
        system_prompt="{question}",
        output_file=str(tmp_path / "results.csv"),
    )
    data = Dataset.from_pandas(QUESTIONS)

    def generate(model, tokenizer, prompt, *args, **kwargs):
        if model == broken:
            raise RuntimeError("out of memory")
        return next(r for q, r in zip(QUESTIONS["question"], RESPONSES[model]) if q in prompt), 1.0

    monkeypatch.setattr(evaluation, "load_eval_recipe_with_overrides", lambda *args: config)
    monkeypatch.setattr(evaluation, "load_raw_dataset", lambda config: data)
    monkeypatch.setattr(inference, "load_raw_dataset", lambda config: data)
    # The stand-in "model" is its checkpoint's path; the real inference loop runs around it.
    monkeypatch.setattr(inference, "load_model_and_tokenizer", lambda config: (config.model_path, object()))
    monkeypatch.setattr(inference, "generate_response", generate)
    if not torch.backends.mps.is_available():
        # torch.mps.empty_cache exists on installs without MPS and raises there; the cleanup after
        # each checkpoint calls it on CPU-only machines until #150 is merged.
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["fai-rl-eval", "--recipe", "recipe.yaml"])

    with pytest.raises(SystemExit) as stopped:
        evaluation.main()

    assert stopped.value.code == 1
    output = capsys.readouterr().out
    assert f"No predictions for checkpoint(s): ['{broken}']" in output
    assert "EVALUATION COMPLETED SUCCESSFULLY" not in output
    assert not (tmp_path / "results-eval-summary.json").exists()
    # The replies of the two checkpoints that did answer are still on disk.
    assert len(pd.read_csv(tmp_path / "results.csv")) == 2 * len(QUESTIONS)
