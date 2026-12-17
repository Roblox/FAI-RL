"""Data-parallel inference launches and merges rank-sharded results."""

import datetime
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference.inference as inference_module
from core.config import InferenceConfig


class _FakeStore:
    def __init__(self):
        self.counters = {}

    def add(self, key, value):
        self.counters[key] = self.counters.get(key, 0) + value
        return self.counters[key]


def test_parse_args_accepts_num_gpus(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["fai-rl-inference", "--recipe", "recipe.yaml", "--num-gpus", "8"],
    )

    args = inference_module.parse_args()

    assert args.num_gpus == 8


def test_multi_gpu_launcher_uses_one_torchrun_process_per_gpu(monkeypatch):
    recorded = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        inference_module.subprocess,
        "call",
        lambda cmd: recorded.setdefault("cmd", cmd) or 0,
    )
    args = SimpleNamespace(
        num_gpus=4,
        recipe="recipe.yaml",
        debug=False,
        nohup=False,
        overrides=["inference.max_new_tokens=32"],
    )

    inference_module._launch_inference_workers(args)

    assert recorded["cmd"][:3] == [
        "torchrun",
        "--standalone",
        "--nproc_per_node=4",
    ]
    assert recorded["cmd"][-3:] == [
        "--recipe",
        "recipe.yaml",
        "inference.max_new_tokens=32",
    ]


def test_distributed_model_replica_is_pinned_to_local_rank(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(inference_module, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(inference_module, "get_optimal_dtype", lambda: torch.bfloat16)
    monkeypatch.setattr(
        inference_module,
        "resolve_transformers_attn_implementation",
        lambda _use_flash: None,
    )

    kwargs = inference_module._build_model_load_kwargs()

    assert kwargs["device_map"] == {"": torch.device("cuda", 2)}


def test_a_failed_rank_prints_its_traceback_without_debug(monkeypatch, capsys):
    def fail(_config, debug=False):
        raise AttributeError("'int' object has no attribute 'type'")

    monkeypatch.setattr(
        inference_module,
        "parse_args",
        lambda: SimpleNamespace(num_gpus=1, nohup=False, debug=False),
    )
    monkeypatch.setattr(inference_module, "is_distributed_launch", lambda: True)
    monkeypatch.setattr(inference_module, "_initialize_distributed_inference", lambda: (1, 1, 2))
    monkeypatch.setattr(inference_module, "load_inference_recipe_with_overrides", lambda _args: SimpleNamespace())
    monkeypatch.setattr(inference_module, "_uses_api", lambda _config: False)
    monkeypatch.setattr(inference_module, "run_inference", fail)

    with pytest.raises(AttributeError):
        inference_module.main()

    err = capsys.readouterr().err
    assert "Traceback" in err
    assert "in fail" in err


def test_distributed_process_group_uses_one_hour_timeout(monkeypatch):
    recorded = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("FAI_RL_DISTRIBUTED_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda **kwargs: recorded.update(kwargs),
    )

    inference_module._initialize_distributed_inference()

    assert recorded == {
        "backend": "gloo",
        "timeout": datetime.timedelta(hours=1),
    }


def test_rank_zero_waits_for_each_rank_completion_marker(monkeypatch, tmp_path):
    output_file = tmp_path / "results.csv"
    inference_module._publish_rank_results(
        str(output_file),
        rank=0,
        world_size=2,
        results=[{"value": "rank-0"}],
    )

    def publish_slow_rank(_seconds):
        inference_module._publish_rank_results(
            str(output_file),
            rank=1,
            world_size=2,
            results=[{"value": "rank-1"}],
        )

    monkeypatch.setattr(inference_module.time, "sleep", publish_slow_rank)

    rank_files, completion_files = inference_module._wait_for_rank_results(
        str(output_file),
        world_size=2,
        timeout_seconds=5,
        poll_interval_seconds=0.01,
    )

    assert [pd.read_pickle(path)["value"].item() for path in rank_files] == [
        "rank-0",
        "rank-1",
    ]
    assert all(Path(path).exists() for path in completion_files)


def test_rank_result_wait_times_out_with_missing_ranks(tmp_path):
    output_file = tmp_path / "results.csv"
    inference_module._publish_rank_results(
        str(output_file),
        rank=0,
        world_size=2,
        results=[],
    )

    with pytest.raises(TimeoutError, match=r"rank\(s\): 1"):
        inference_module._wait_for_rank_results(
            str(output_file),
            world_size=2,
            timeout_seconds=0,
        )


def test_distributed_ranks_process_disjoint_rows_and_rank_zero_merges(
    monkeypatch, tmp_path
):
    output_file = tmp_path / "results.csv"
    rows = [{"question": f"question-{i}"} for i in range(6)]
    config = InferenceConfig(
        model_paths=["checkpoint-100"],
        dataset_name="unused",
        dataset_columns=["question"],
        system_prompt="{question}",
        output_file=str(output_file),
    )

    monkeypatch.setattr(inference_module, "load_raw_dataset", lambda _config: rows)
    monkeypatch.setattr(
        inference_module,
        "load_model_and_tokenizer",
        lambda _config: (object(), object()),
    )
    monkeypatch.setattr(
        inference_module,
        "generate_response",
        lambda _model, _tokenizer, prompt, _config, **_kwargs: (
            f"answer-{prompt}",
            0.5,
        ),
    )
    # Run rank 1 followed by rank 0 in one process. Rank 0 must consume rank 1's
    # completion marker without requiring a torch.distributed collective.
    fake_store = _FakeStore()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed.distributed_c10d,
        "_get_default_store",
        lambda: fake_store,
    )
    monkeypatch.setattr(
        inference_module,
        "_distributed_run_id",
        lambda _rank, _world_size: "merge-test",
    )
    monkeypatch.setenv("WORLD_SIZE", "2")

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    inference_module.run_inference(config)
    assert not output_file.exists()

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    inference_module.run_inference(config)

    result = pd.read_csv(output_file)
    assert result["question"].tolist() == [f"question-{i}" for i in range(6)]
    assert result["response"].tolist() == [
        f"answer-question-{i}" for i in range(6)
    ]
    assert not list(tmp_path.glob("*.pkl"))
    assert not list(tmp_path.glob("*.complete"))


def test_claim_dataset_indices_single_process():
    indices = list(
        inference_module._claim_dataset_indices(
            checkpoint_idx=0,
            total_examples=10,
            world_size=1,
        )
    )
    assert indices == list(range(10))


def test_claim_dataset_indices_requires_distributed_store(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="initialized torch.distributed"):
        list(
            inference_module._claim_dataset_indices(
                checkpoint_idx=0,
                total_examples=10,
                world_size=2,
                run_id="missing-store-test",
            )
        )


def test_claim_dataset_indices_with_distributed_store(monkeypatch):
    fake_store = _FakeStore()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed.distributed_c10d,
        "_get_default_store",
        lambda: fake_store,
    )

    iter0 = inference_module._claim_dataset_indices(
        checkpoint_idx=0,
        total_examples=5,
        world_size=2,
        run_id="claim-test",
        chunk_size=3,
    )
    iter1 = inference_module._claim_dataset_indices(
        checkpoint_idx=0,
        total_examples=5,
        world_size=2,
        run_id="claim-test",
        chunk_size=3,
    )

    rank0_items = [next(iter0), next(iter0), next(iter0)]
    assert rank0_items == [0, 1, 2]

    rank1_items = [next(iter1), next(iter1)]
    assert rank1_items == [3, 4]

    assert list(iter0) == []
    assert list(iter1) == []


def test_claim_dataset_indices_isolates_repeated_runs(monkeypatch):
    fake_store = _FakeStore()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed.distributed_c10d,
        "_get_default_store",
        lambda: fake_store,
    )

    first_run = list(
        inference_module._claim_dataset_indices(
            checkpoint_idx=0,
            total_examples=5,
            world_size=2,
            run_id="run-1",
        )
    )
    second_run = list(
        inference_module._claim_dataset_indices(
            checkpoint_idx=0,
            total_examples=5,
            world_size=2,
            run_id="run-2",
        )
    )

    assert first_run == list(range(5))
    assert second_run == list(range(5))


def test_dynamic_scheduling_preserves_order_with_uneven_ranks(tmp_path):
    output_file = tmp_path / "results.csv"
    rank1_results = [
        {"question": "q0", "response": "r0", inference_module._RESULT_ORDER_COLUMN: 0},
        {"question": "q1", "response": "r1", inference_module._RESULT_ORDER_COLUMN: 1},
        {"question": "q3", "response": "r3", inference_module._RESULT_ORDER_COLUMN: 3},
        {"question": "q4", "response": "r4", inference_module._RESULT_ORDER_COLUMN: 4},
    ]
    rank0_results = [
        {"question": "q2", "response": "r2", inference_module._RESULT_ORDER_COLUMN: 2},
        {"question": "q5", "response": "r5", inference_module._RESULT_ORDER_COLUMN: 5},
    ]

    inference_module._publish_rank_results(str(output_file), rank=1, world_size=2, results=rank1_results)
    inference_module._publish_rank_results(str(output_file), rank=0, world_size=2, results=rank0_results)

    rank_files, _completion_files = inference_module._wait_for_rank_results(str(output_file), world_size=2)
    rank_frames = [pd.read_pickle(f) for f in rank_files]
    df = pd.concat(rank_frames, ignore_index=True)
    df = (
        df.sort_values(inference_module._RESULT_ORDER_COLUMN, kind="stable")
        .drop(columns=[inference_module._RESULT_ORDER_COLUMN])
        .reset_index(drop=True)
    )
    df.to_csv(output_file, index=False)

    merged = pd.read_csv(output_file)
    assert merged["question"].tolist() == ["q0", "q1", "q2", "q3", "q4", "q5"]
    assert merged["response"].tolist() == ["r0", "r1", "r2", "r3", "r4", "r5"]


def test_inference_chunk_size_env_override(monkeypatch):
    monkeypatch.setenv("FAI_RL_INFERENCE_CHUNK_SIZE", "8")
    assert inference_module._inference_chunk_size() == 8

    monkeypatch.setenv("FAI_RL_INFERENCE_CHUNK_SIZE", "invalid")
    assert inference_module._inference_chunk_size() == 1

    monkeypatch.setenv("FAI_RL_INFERENCE_CHUNK_SIZE", "-5")
    assert inference_module._inference_chunk_size() == 1


def _multiprocess_test_worker(rank, world_size, output_file, store_path):
    import os
    import time
    from pathlib import Path

    import torch.distributed as dist

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        "gloo",
        init_method=Path(store_path).resolve().as_uri(),
        rank=rank,
        world_size=world_size,
    )

    rows = [{"id": i, "question": f"question-{i}"} for i in range(12)]
    config = InferenceConfig(
        model_paths=["checkpoint-100", "checkpoint-200"],
        dataset_name="test_dataset",
        dataset_columns=["id", "question"],
        system_prompt="{question}",
        output_file=output_file,
    )

    inference_module.load_raw_dataset = lambda _config: rows
    inference_module.load_model_and_tokenizer = lambda _config: (object(), object())

    def fake_generate(_model, _tokenizer, prompt, _config, **_kwargs):
        idx = int(prompt.split("-")[1])
        if idx % 2 == 0 and rank == 0:
            time.sleep(0.05)
        return (f"answer-{prompt}", 0.95)

    inference_module.generate_response = fake_generate
    try:
        inference_module.run_inference(config)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_end_to_end_multiprocess_dynamic_inference_preserves_order(tmp_path):
    output_file = str(tmp_path / "results.csv")
    world_size = 2
    torch.multiprocessing.spawn(
        _multiprocess_test_worker,
        args=(world_size, output_file, str(tmp_path / "distributed-store")),
        nprocs=world_size,
        join=True,
    )

    df = pd.read_csv(output_file)
    assert df["checkpoint"].tolist() == (
        ["checkpoint-100"] * 12 + ["checkpoint-200"] * 12
    )
    assert df["id"].tolist() == list(range(12)) * 2
    assert df["question"].tolist() == [
        f"question-{i}" for i in range(12)
    ] * 2
    assert df["response"].tolist() == [
        f"answer-question-{i}" for i in range(12)
    ] * 2
