from pathlib import Path

import cv2
import numpy as np
import pytest

from tinymonodepth.contracts import ImageShape
from tinymonodepth.preprocess import read_rgb, sample_paths


def test_identity_preprocess_preserves_geometry_and_rgb(tmp_path: Path):
    bgr = np.zeros((32, 64, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255
    path = tmp_path / "blue.png"
    assert cv2.imwrite(str(path), bgr)
    tensor = read_rgb(path, ImageShape(32, 64), mode="identity")
    assert tensor.shape == (3, 32, 64)
    assert tensor.dtype == np.float32
    assert np.all(tensor[0] == 0)
    assert np.all(tensor[2] == 1)


def test_identity_preprocess_rejects_wrong_shape(tmp_path: Path):
    path = tmp_path / "wrong.png"
    assert cv2.imwrite(str(path), np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="identity preprocessing requires"):
        read_rgb(path, ImageShape(32, 64), mode="identity")


def test_sampling_is_deterministic():
    paths = [Path(f"{index}.jpg") for index in range(20)]
    assert sample_paths(paths, 5, seed=7) == sample_paths(paths, 5, seed=7)
