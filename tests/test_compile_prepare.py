from pathlib import Path

import cv2
import numpy as np

from tinymonodepth.contracts import ImageShape
from tinymonodepth.quantization.compile_x5 import compile_x5


def test_prepare_only_writes_reproducible_contract(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"placeholder-for-prepare-only")
    images = tmp_path / "images"
    images.mkdir()
    assert cv2.imwrite(str(images / "frame.png"), np.zeros((32, 64, 3), dtype=np.uint8))
    result = compile_x5(
        workspace=tmp_path,
        onnx=onnx,
        output_dir="outputs/candidate",
        shape=ImageShape(32, 64),
        cal_images=images,
        cal_sample_num=1,
        prepare_only=True,
    )
    assert result["status"] == "prepared"
    assert result["input"]["runtime_format"] == "NV12"
    assert result["quantized"] == "int16"
    output = tmp_path / "outputs/candidate"
    assert (output / "config.yaml").is_file()
    assert (output / "calibration_manifest.json").is_file()
    assert (output / "compile_manifest.json").is_file()
