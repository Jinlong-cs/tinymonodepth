from pathlib import Path

import cv2
import numpy as np

from tinymonodepth.contracts import ImageShape
from tinymonodepth.hashing import sha256_file
from tinymonodepth.quantization.compile_x5 import compile_x5


def _write_export_contract(tmp_path: Path) -> tuple[Path, Path]:
    import json

    import onnx
    from onnx import TensorProto, helper

    onnx_path = tmp_path / "model.onnx"
    node = helper.make_node("ReduceMean", ["images"], ["depth"], axes=[1], keepdims=1)
    graph = helper.make_graph(
        [node],
        "depth",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 64])],
        [helper.make_tensor_value_info("depth", TensorProto.FLOAT, [1, 1, 32, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.save(model, onnx_path)
    manifest_path = tmp_path / "model.export.json"
    manifest = {
        "schema_version": 1,
        "profile": "full",
        "source_checkpoint_sha256": "0" * 64,
        "input": {
            "name": "images",
            "shape": [1, 3, 32, 64],
            "layout": "NCHW",
            "dtype": "FLOAT",
            "color": "RGB",
            "range": "0..1",
            "runtime_format": "NV12",
            "runtime_space_and_range": "bt601_video",
        },
        "output": {"name": "depth", "shape": [1, 1, 32, 64], "layout": "NCHW", "dtype": "FLOAT"},
        "calibration": {"cal_a": 1.0, "cal_b": 0.0},
        "onnx": {"sha256": sha256_file(onnx_path)},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return onnx_path, manifest_path


def test_prepare_only_writes_reproducible_contract(tmp_path: Path):
    onnx, export_manifest = _write_export_contract(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    assert cv2.imwrite(str(images / "frame.png"), np.zeros((32, 64, 3), dtype=np.uint8))
    result = compile_x5(
        workspace=tmp_path,
        onnx=onnx,
        output_dir="outputs/candidate",
        shape=ImageShape(32, 64),
        export_manifest=export_manifest,
        cal_images=images,
        cal_sample_num=1,
        prepare_only=True,
    )
    assert result["status"] == "prepared"
    assert result["input"]["runtime_format"] == "NV12"
    assert result["input"]["input_space_and_range"] == "bt601_video"
    assert result["quantized"] == "int16"
    assert result["quantization_policy"] == "all-int16-requested"
    assert result["execution"]["mode"] == "prepare-only"
    assert result["export_manifest_sha256"] == sha256_file(export_manifest)
    output = tmp_path / "outputs/candidate"
    assert (output / "config.yaml").is_file()
    assert (output / "calibration_manifest.json").is_file()
    assert (output / "compile_manifest.json").is_file()
