import os
import sys
from pathlib import Path

import pytest

# Ensure the repo root is importable so `utils.*` / `trainers.*` resolve.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import video_utils


# --------------------------- _sample_kwargs -------------------------------

def test_sample_kwargs_prefers_fps_over_num_frames():
    assert video_utils._sample_kwargs(num_frames=8, fps=2.0) == {"fps": 2.0}


def test_sample_kwargs_falls_back_to_num_frames():
    assert video_utils._sample_kwargs(num_frames=8, fps=None) == {"num_frames": 8}


def test_sample_kwargs_empty_when_neither_set():
    assert video_utils._sample_kwargs(num_frames=None, fps=None) == {}


# ------------------------ frame-sampling config ---------------------------

def _video_data_config(**overrides):
    from core.config import DataConfig, DatasetInfo

    return DataConfig(datasets=[DatasetInfo(name="d", video_columns=["video"])], **overrides)


@pytest.mark.parametrize(
    "overrides",
    [{}, {"video_num_frames": None, "video_fps": 2.0}, {"video_num_frames": 8, "video_fps": 1}],
)
def test_valid_video_sampling_settings_are_accepted(overrides):
    from core.config import InferenceConfig

    _video_data_config(**overrides)
    InferenceConfig(video_columns=["video"], **overrides)


def test_video_sampling_requires_a_setting_only_when_videos_are_configured():
    from core.config import DataConfig, InferenceConfig

    with pytest.raises(ValueError, match="data.video_num_frames or data.video_fps"):
        _video_data_config(video_num_frames=None)
    with pytest.raises(ValueError, match="inference.video_num_frames or inference.video_fps"):
        InferenceConfig(video_columns=["video"], video_num_frames=None)
    DataConfig(video_num_frames=None)
    InferenceConfig(video_num_frames=None)


@pytest.mark.parametrize("num_frames", [0, -1, 2.5, True, "8"])
def test_invalid_video_num_frames_is_rejected(num_frames):
    from core.config import DataConfig, InferenceConfig

    with pytest.raises(ValueError, match="data.video_num_frames must be a positive integer"):
        DataConfig(video_num_frames=num_frames)
    with pytest.raises(ValueError, match="inference.video_num_frames must be a positive integer"):
        InferenceConfig(video_num_frames=num_frames)


@pytest.mark.parametrize("fps", [0, -1.0, float("nan"), float("inf"), True, "2"])
def test_invalid_video_fps_is_rejected(fps):
    from core.config import DataConfig, InferenceConfig

    with pytest.raises(ValueError, match="data.video_fps must be a finite number greater than 0"):
        DataConfig(video_fps=fps)
    with pytest.raises(ValueError, match="inference.video_fps must be a finite number"):
        InferenceConfig(video_fps=fps)


# ------------------------------ fetch_video -------------------------------

def test_fetch_video_caches_raw_file_and_decodes_once(tmp_path, monkeypatch):
    """A URL is downloaded once, cached on disk (md5 path), and re-served from
    the cache on the second call without re-downloading."""
    downloads = {"n": 0}

    def fake_fetch_url(url, timeout, retries):
        downloads["n"] += 1
        return b"FAKE_VIDEO_BYTES"

    decoded_paths = []

    def fake_decode(path, *, num_frames, fps, backend):
        decoded_paths.append(path)
        return f"frames::{num_frames}"

    monkeypatch.setattr(video_utils, "_fetch_url", fake_fetch_url)
    monkeypatch.setattr(video_utils, "_decode", fake_decode)

    url = "https://example.com/clip.mp4"
    cache_dir = str(tmp_path / "vcache")

    out1 = video_utils.fetch_video(url, num_frames=4, cache_dir=cache_dir)
    out2 = video_utils.fetch_video(url, num_frames=4, cache_dir=cache_dir)

    assert out1 == "frames::4" and out2 == "frames::4"
    # Downloaded exactly once; second call hits the disk cache.
    assert downloads["n"] == 1
    # Exactly one cached file was written and both decodes read that path.
    cached = os.listdir(cache_dir)
    assert len(cached) == 1
    assert decoded_paths[0] == decoded_paths[1] == os.path.join(cache_dir, cached[0])


def test_fetch_video_local_path_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_utils.fetch_video(str(tmp_path / "nope.mp4"))


def test_fetch_video_dict_dispatches_on_url_key(monkeypatch):
    monkeypatch.setattr(video_utils, "_fetch_url", lambda url, t, r: b"X")
    monkeypatch.setattr(video_utils, "_decode", lambda p, **k: "ok")
    assert video_utils.fetch_video({"url": "https://e/x.mp4"}, num_frames=2) == "ok"


def test_fetch_video_rejects_unknown_type():
    with pytest.raises(TypeError):
        video_utils.fetch_video(12345)


def test_as_video_metadata_dict_keeps_fps_and_frame_indices():
    class FakeMeta:
        def __iter__(self):
            return iter(
                ["total_num_frames", "fps", "width", "height", "duration", "frames_indices"]
            )

        def __getitem__(self, key):
            return {
                "total_num_frames": 240,
                "fps": 30.0,
                "width": 1280,
                "height": 720,
                "duration": 8.0,
                "frames_indices": [0, 8, 16],
            }[key]

    got = video_utils.as_video_metadata_dict(FakeMeta())
    assert got["fps"] == 30.0
    assert got["total_num_frames"] == 240
    assert got["frames_indices"] == [0, 8, 16]


def test_fetch_video_return_metadata_includes_decode_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(video_utils, "_fetch_url", lambda url, t, r: b"X")

    def fake_decode(path, *, num_frames, fps, backend):
        return "frames", {"fps": 24.0, "total_num_frames": 48, "frames_indices": [0, 2, 4]}

    monkeypatch.setattr(video_utils, "_decode", fake_decode)
    frames, metadata = video_utils.fetch_video(
        "https://e/x.mp4", num_frames=3, return_metadata=True
    )
    assert frames == "frames"
    assert metadata["fps"] == 24.0
    assert metadata["frames_indices"] == [0, 2, 4]


# --------------------------- collator behavior ----------------------------

def test_video_injecting_proxy_only_injects_on_image_calls():
    from trainers.vlm_collator import _VideoInjectingProcessor

    seen = []

    class FakeProc:
        def __call__(self, *args, **kwargs):
            seen.append(kwargs)
            return "out"

    videos = [["frames"]]
    metadata = [[{"fps": 30.0, "frames_indices": [0, 10]}]]
    proxy = _VideoInjectingProcessor(FakeProc(), videos, video_metadata=metadata)

    # Prompt/LM call carries images -> videos injected.
    proxy(images=None, text=["t"])
    # Completion call carries only text -> videos NOT injected.
    proxy(text=["c"])

    assert seen[0].get("videos") == videos
    assert seen[0].get("video_metadata") == metadata
    assert seen[0].get("do_sample_frames") is False
    assert "videos" not in seen[1]
    assert "video_metadata" not in seen[1]


def test_extract_videos_none_when_empty_else_list():
    from trainers.vlm_collator import VideoAwareVLMCollator

    assert VideoAwareVLMCollator._extract_videos([{"images": []}, {"videos": []}]) == (
        None,
        None,
    )
    videos, metadata = VideoAwareVLMCollator._extract_videos(
        [{"videos": ["f"]}, {"videos": []}]
    )
    assert videos == [["f"], []]
    assert metadata is None


def test_extract_videos_unpacks_frames_and_metadata():
    from trainers.vlm_collator import VideoAwareVLMCollator

    videos, metadata = VideoAwareVLMCollator._extract_videos(
        [
            {
                "videos": [
                    {
                        "frames": "clip-a",
                        "video_metadata": {"fps": 24.0, "frames_indices": [0, 8]},
                    }
                ]
            },
            {"videos": []},
        ]
    )
    assert videos == [["clip-a"], []]
    assert metadata == [[{"fps": 24.0, "frames_indices": [0, 8]}], []]


def test_collator_feeds_videos_for_conversational_rows():
    import torch

    from trainers.vlm_collator import VideoAwareVLMCollator

    seen = []

    class FakeProc:
        # Like transformers' ProcessorMixin: tokenize=True tokenizes inside
        # apply_chat_template, bypassing any wrapper around the processor.
        def apply_chat_template(self, conversation, tokenize=False, **kwargs):
            if tokenize:
                return self(text=["rendered"] * len(conversation), images=None)
            return "rendered"

        def __call__(self, text, **kwargs):
            seen.append({"text": text, **kwargs})
            ids = torch.ones(len(text), 3, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    collator = VideoAwareVLMCollator(processor=FakeProc())
    batch = collator(
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "video"}, {"type": "text", "text": "Describe."}],
                    }
                ],
                "images": [],
                "videos": ["clip-a"],
            }
        ]
    )

    assert seen[0]["text"] == ["rendered"]
    assert seen[0]["videos"] == [["clip-a"]]
    assert batch["labels"].tolist() == [[1, 1, 1]]
