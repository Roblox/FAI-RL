"""fai-rl-eval scores replies that are empty, the word None, or bare numbers."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluations import eval as evaluation

QUESTIONS = pd.DataFrame(
    {
        "question": ["2 + 2?", "3 + 3?", "4 + 4?"],
        "answer": ["2 + 2 = 4\n#### 4", "3 + 3 = 6\n#### 6", "4 + 4 = 8\n#### 8"],
    }
)


def _evaluate(monkeypatch, tmp_path, responses):
    """Run the evaluation with inference replaced by a results CSV written the way inference writes it."""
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
        rows = pd.DataFrame({"question": QUESTIONS["question"], "response": responses})
        rows.to_csv(output_file, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    monkeypatch.setattr(evaluation, "load_eval_recipe_with_overrides", lambda *args: config)
    monkeypatch.setattr(evaluation, "load_evaluation_dataset", lambda *args: QUESTIONS)
    monkeypatch.setattr(evaluation, "run_inference", write_results)
    results = evaluation.run_comprehensive_evaluation("recipe.yaml")
    summary = json.loads((tmp_path / "results-eval-summary.json").read_text())
    assert summary["metrics"] == results["metrics"]
    return results["metrics"]


@pytest.mark.parametrize("unreadable", ["", None, "None", "N/A", "null"])
def test_reply_without_an_answer_is_counted_not_fatal(monkeypatch, tmp_path, unreadable):
    metrics = _evaluate(monkeypatch, tmp_path, ['{"answer": "4"}', unreadable, '{"answer": "8"}'])
    assert metrics["total_examples"] == 3
    assert metrics["correct_predictions"] == 2
    assert metrics["invalid_predictions"] == 1
    assert metrics["overall_accuracy"] == pytest.approx(2 / 3)


def test_replies_that_are_all_bare_numbers_are_read_as_text(monkeypatch, tmp_path):
    metrics = _evaluate(monkeypatch, tmp_path, ["4", "6", "8"])
    assert metrics["correct_predictions"] == 3
    assert metrics["overall_accuracy"] == 1.0


def test_reply_and_checkpoint_columns_are_read_back_as_written(monkeypatch, tmp_path):
    """Custom column names, and checkpoint names that look like numbers: "001" and "1" are two checkpoints."""
    output_file = str(tmp_path / "results.csv")
    config = SimpleNamespace(response_column="reply", checkpoint_column="ckpt", output_file=output_file)
    written = pd.DataFrame(
        {
            "question": ["2 + 2?", "3 + 3?", "2 + 2?", "3 + 3?"],
            "ckpt": ["001", "001", "1", "1"],
            "reply": ["4", "", "4", "6"],
        }
    )

    def write_results(config, debug):
        written.to_csv(output_file, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    monkeypatch.setattr(evaluation, "run_inference", write_results)
    results = evaluation.run_inference_for_evaluation(config)

    assert results["ckpt"].tolist() == ["001", "001", "1", "1"]
    assert results["reply"].tolist() == ["4", "", "4", "6"]
