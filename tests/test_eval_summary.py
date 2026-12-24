"""fai-rl-eval writes its summary when a dataset column holds arrays, as the choices of MMLU do."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluations import eval as evaluation

QUESTIONS = [
    {"question": "2 + 2?", "choices": ["3", "4", "5", "6"], "answer": 1},
    {"question": "3 + 3?", "choices": ["5", "6", "7", "8"], "answer": 1},
]


def test_multiple_choice_summary_is_written_as_json(monkeypatch, tmp_path):
    output_file = str(tmp_path / "results.csv")
    config = SimpleNamespace(
        dataset_name="cais/mmlu",
        dataset_subset="all",
        dataset_split="test",
        dataset_columns=["question", "choices", "answer"],
        ground_truth_column="answer",
        response_column="response",
        checkpoint_column="checkpoint",
        choice_labels=["A", "B", "C", "D"],
        system_prompt="",
        output_file=output_file,
    )

    def write_results(config, debug):
        rows = pd.DataFrame({"question": [q["question"] for q in QUESTIONS], "response": ['{"answer": "B"}'] * 2})
        rows.to_csv(output_file, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    monkeypatch.setattr(evaluation, "load_eval_recipe_with_overrides", lambda *args: config)
    # A real Dataset: its to_pandas() hands the choices over as numpy arrays.
    monkeypatch.setattr(evaluation, "load_raw_dataset", lambda config: Dataset.from_list(QUESTIONS))
    monkeypatch.setattr(evaluation, "run_inference", write_results)

    results = evaluation.run_comprehensive_evaluation("recipe.yaml")

    assert results["metrics"]["overall_accuracy"] == 1.0
    summary = json.loads((tmp_path / "results-eval-summary.json").read_text())
    assert summary["metrics"] == results["metrics"]
    assert [row["choices"] for row in summary["detailed_results"]] == [q["choices"] for q in QUESTIONS]
    assert [row["answer"] for row in summary["detailed_results"]] == [1, 1]
    assert (tmp_path / "results-eval.csv").exists()
