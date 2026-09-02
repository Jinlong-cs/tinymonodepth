from pathlib import Path

import numpy as np
import pytest

from tinymonodepth.evaluation import load_depth_pairs
from tinymonodepth.stage_c import STAGE_C_EPOCH_CHOICES


def test_mixed_camera_scope_resolves_existing_pairs(tmp_path: Path):
    image = tmp_path / "images" / "test" / "rear_scene" / "000001_2.jpg"
    depth = tmp_path / "depth" / "test" / "rear_scene" / "000001_2.npy"
    image.parent.mkdir(parents=True)
    depth.parent.mkdir(parents=True)
    image.write_bytes(b"jpeg")
    np.save(depth, np.ones((2, 3), dtype=np.float32))
    split = tmp_path / "mixed.txt"
    split.write_text(f"{image}\n", encoding="utf-8")
    data = tmp_path / "data.yaml"
    data.write_text(
        f"path: {tmp_path}\ntrain: {split}\nval: {split}\n"
        "camera_scope: mixed-front-rear\nnc: 1\nnames: [depth]\n",
        encoding="utf-8",
    )

    pairs, metadata = load_depth_pairs(data, "val")

    assert len(pairs) == 1
    assert pairs[0].depth == depth
    assert pairs[0].scene == "rear_scene"
    assert metadata["camera_scope"] == "mixed-front-rear"


def test_unknown_camera_scope_is_rejected(tmp_path: Path):
    data = tmp_path / "data.yaml"
    data.write_text("path: .\nval: nowhere\ncamera_scope: arbitrary\n", encoding="utf-8")
    with pytest.raises(ValueError, match="camera_scope"):
        load_depth_pairs(data, "val")


def test_formal_training_supports_exactly_100_epochs():
    assert 100 in STAGE_C_EPOCH_CHOICES
