"""Every shipped evaluation recipe, from the command's arguments to its exit status."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference.inference as inference
import utils.api_utils as api_utils
from evaluations import eval as evaluation

RECIPES = sorted((REPO_ROOT / "recipes" / "evaluation").rglob("*.yaml"))
LOCAL_RECIPES = [path for path in RECIPES if "<YOUR_API_KEY>" not in path.read_text()]
API_RECIPES = [path for path in RECIPES if "<YOUR_API_KEY>" in path.read_text()]

MMLU = [
    {"question": "2 + 2?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"},
    {"question": "3 + 3?", "choices": ["5", "6", "7", "8"], "answer": 1, "subject": "math"},
    {"question": "4 + 4?", "choices": ["7", "8", "9", "10"], "answer": 1, "subject": "math"},
]
GSM8K = [{"question": q["question"], "answer": f"#### {q['choices'][1]}"} for q in MMLU]


def _questions(recipe):
    return GSM8K if "gsm8k" in recipe.parts else MMLU


def _settings(recipe):
    return yaml.safe_load(recipe.read_text())["evaluation"]


def _run_command(monkeypatch, tmp_path, recipe, *overrides):
    """`fai-rl-eval --recipe RECIPE OVERRIDES...` in an empty folder; returns main()'s value and the summary."""
    data = Dataset.from_list(_questions(recipe))  # a real Dataset: list columns come back as numpy arrays
    monkeypatch.setattr(evaluation, "load_raw_dataset", lambda config: data)
    monkeypatch.setattr(inference, "load_raw_dataset", lambda config: data)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["fai-rl-eval", "--recipe", str(recipe), *overrides])
    status = evaluation.main()
    output_file = _settings(recipe)["output_file"]
    summary = json.loads((tmp_path / output_file.replace(".csv", "-eval-summary.json")).read_text())
    return status, summary


@pytest.mark.parametrize("recipe", LOCAL_RECIPES, ids=lambda path: path.stem)
def test_local_recipe_finishes_with_its_scores_and_status_0(recipe, monkeypatch, tmp_path):
    """The recipe as shipped, with a model that answers the first question right and the others wrong."""
    first = _questions(recipe)[0]
    reply = '{"answer": "4"}' if "gsm8k" in recipe.parts else '{"answer": "B"}'
    wrong = '{"answer": "1"}' if "gsm8k" in recipe.parts else '{"answer": "D"}'

    def generate(model, tokenizer, prompt, *args, **kwargs):
        return (reply if first["question"] in prompt else wrong), 1.0

    monkeypatch.setattr(inference, "load_model_and_tokenizer", lambda config: (object(), object()))
    monkeypatch.setattr(inference, "generate_response", generate)
    if not torch.backends.mps.is_available():
        # torch.mps.empty_cache exists on installs without MPS and raises there; the cleanup after
        # each checkpoint calls it on CPU-only machines until #150 is merged.
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)

    status, summary = _run_command(monkeypatch, tmp_path, recipe)

    assert status == 0
    checkpoints = _settings(recipe).get("model_paths") or []
    metrics = summary["metrics"]
    per_checkpoint = [metrics[path] for path in checkpoints] if len(checkpoints) > 1 else [metrics]
    for checkpoint_metrics in per_checkpoint:
        assert checkpoint_metrics["total_examples"] == 3
        assert checkpoint_metrics["correct_predictions"] == 1
        assert checkpoint_metrics["invalid_predictions"] == 0


@pytest.fixture
def chat_server():
    """A chat-completions server on localhost: answers B, except for the question it is told to fail (HTTP 503)."""
    state = {"fail": None, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            state["requests"] += 1
            failed = state["fail"] and state["fail"] in json.dumps(body.get("messages"))
            reply = {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"answer": "B"}'},
                                  "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
            data = json.dumps({"error": "unavailable"} if failed else reply).encode()
            self.send_response(503 if failed else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("recipe", API_RECIPES, ids=lambda path: path.stem)
def test_api_recipe_counts_a_failed_request_and_finishes(recipe, chat_server, monkeypatch, tmp_path):
    """One of three requests fails on every try: the other two are scored, the failed one counts as invalid."""
    chat_server["fail"] = MMLU[1]["question"]
    monkeypatch.setattr(api_utils, "_sleep", lambda seconds: None)  # no waiting between the retries

    status, summary = _run_command(
        monkeypatch, tmp_path, recipe,
        f"evaluation.api_endpoint={chat_server['url']}", "evaluation.api_key=test-key",
    )

    assert status == 0
    assert chat_server["requests"] > 3  # the failed request was retried
    metrics = summary["metrics"]
    assert (metrics["total_examples"], metrics["correct_predictions"], metrics["invalid_predictions"]) == (3, 2, 1)
    assert metrics["overall_accuracy"] == pytest.approx(2 / 3)
    # The inference summary beside the results file holds the settings, with the key masked.
    inference_summary = (tmp_path / _settings(recipe)["output_file"].replace(".csv", "_summary.json")).read_text()
    assert "test-key" not in inference_summary
    assert json.loads(inference_summary)["config"]["api_key"] == "***"
