import io
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.media_utils import collect_media_sources


def test_collect_media_sources_skips_missing_scalar_values():
    values = [
        "https://example.com/image.jpg",
        None,
        float("nan"),
        pd.NA,
        "",
        "   ",
    ]

    assert collect_media_sources(values) == ["https://example.com/image.jpg"]


def test_collect_media_sources_flattens_lists_and_preserves_order():
    values = [
        ["s3://bucket/one.jpg", None, float("nan")],
        "  s3://bucket/two.jpg  ",
        ("s3://bucket/three.jpg", ""),
    ]

    assert collect_media_sources(values) == [
        "s3://bucket/one.jpg",
        "s3://bucket/two.jpg",
        "s3://bucket/three.jpg",
    ]


def test_collect_media_sources_keeps_embedded_images_as_they_are():
    embedded = {"bytes": b"RIFF\x00\x00WEBP", "path": None}
    raw = b"\x89PNG\r\n"

    assert collect_media_sources([embedded, [raw]]) == [embedded, raw]


def test_a_row_with_an_embedded_image_struct_yields_its_image():
    from types import SimpleNamespace

    from PIL import Image

    from inference.inference import fetch_example_images

    buf = io.BytesIO()
    Image.new("RGB", (4, 3), "red").save(buf, format="WEBP")
    config = SimpleNamespace(image_columns=["image_0"], max_image_pixels=None)

    images = fetch_example_images(config, {"image_0": {"bytes": buf.getvalue(), "path": None}})

    assert [img.size for img in images] == [(4, 3)]
