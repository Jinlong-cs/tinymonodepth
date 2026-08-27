from pathlib import Path

import cv2
import numpy as np

from tinymonodepth.contracts import ImageShape
from tinymonodepth.quantization.calibration import write_calibration_tensors


def test_calibration_tensor_is_raw_rgb_float32(tmp_path: Path):
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    image[:, :, 2] = 64
    image_path = tmp_path / "image.png"
    assert cv2.imwrite(str(image_path), image)
    tensors, manifest = write_calibration_tensors([image_path], tmp_path / "cal", ImageShape(32, 64))
    array = np.fromfile(tensors[0], dtype=np.float32).reshape(1, 3, 32, 64)
    assert np.all(array[:, 0] == 64)
    assert np.all(array[:, 1:] == 0)
    assert manifest["normalization"].endswith("mapper applies data_scale=1/255")
    assert manifest["count"] == 1
