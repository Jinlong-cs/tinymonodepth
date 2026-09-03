from pathlib import Path

import cv2
import numpy as np
import pytest

from tinymonodepth.contracts import ImageShape
from tinymonodepth.hashing import sha256_file
from tinymonodepth.quantization.compile_x5 import _validate_manifest, compile_x5


def _write_export_contract(
    tmp_path: Path,
    *,
    input_name: str = "images",
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 64),
    tensor_type: int | None = None,
) -> tuple[Path, Path]:
    import json

    import onnx
    from onnx import TensorProto, helper

    tensor_type = TensorProto.FLOAT if tensor_type is None else tensor_type
    onnx_path = tmp_path / "model.onnx"
    node = helper.make_node("ReduceMean", [input_name], ["depth"], axes=[1], keepdims=1)
    graph = helper.make_graph(
        [node],
        "depth",
        [helper.make_tensor_value_info(input_name, tensor_type, list(input_shape))],
        [helper.make_tensor_value_info("depth", tensor_type, [input_shape[0], 1, input_shape[2], input_shape[3]])],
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
            "name": input_name,
            "shape": list(input_shape),
            "layout": "NCHW",
            "dtype": TensorProto.DataType.Name(tensor_type),
            "color": "RGB",
            "range": "0..1",
            "runtime_format": "NV12",
            "runtime_space_and_range": "bt601_video",
            "geometry": "identity 640x352; any resize must be recorded by consumer",
        },
        "output": {
            "name": "depth",
            "shape": [input_shape[0], 1, input_shape[2], input_shape[3]],
            "layout": "NCHW",
            "dtype": TensorProto.DataType.Name(tensor_type),
            "meaning": "positive depth in model units",
            "quantization": (
                "float ONNX; Horizon dtype/scale must be read from compiled tensor properties"
            ),
        },
        "calibration": {
            "cal_a": 1.0,
            "cal_b": 0.0,
            "formula": "already applied in graph",
            "log_clamp": [-4.0, 5.0],
            "resize": "none; graph output is full resolution",
        },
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
    assert result["input"]["runtime_color_contract"] == "nv12_bt601_video"
    assert result["artifact_identity"] == {
        "prefix": "model_bayese_64x32_nv12_bt601_video",
        "bin_filename": "model_bayese_64x32_nv12_bt601_video.bin",
        "quantized_onnx_filename": (
            "model_bayese_64x32_nv12_bt601_video_quantized_model.onnx"
        ),
    }
    assert result["output_contract"]["profile"] == "full"
    assert result["output_contract"]["decode"]["cal_a"] == 1.0
    assert result["output_contract"]["decode"]["cal_b"] == 0.0
    assert result["output_contract"]["decoded"]["shape"] == [1, 1, 32, 64]
    assert result["output_contract"]["decoded"]["semantics"] == "metric_depth_meters"
    assert result["required_toolchain"]["versions"]["hb_mapper"] == "1.24.3"
    assert result["quantized"] == "int16"
    assert result["quantization_policy"] == "all-int16-requested"
    assert result["execution"]["mode"] == "prepare-only"
    assert result["export_manifest_sha256"] == sha256_file(export_manifest)
    output = tmp_path / "outputs/candidate"
    assert (output / "config.yaml").is_file()
    assert "model_bayese_64x32_nv12_bt601_video" in (
        output / "config.yaml"
    ).read_text(encoding="utf-8")
    assert (output / "calibration_manifest.json").is_file()
    assert (output / "compile_manifest.json").is_file()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"input_name": "camera_tensor"}, "manifest input name"),
        ({"input_shape": (1, 4, 32, 64)}, "manifest input shape"),
    ],
)
def test_manifest_rejects_consistently_wrong_input_contract(tmp_path: Path, kwargs, match):
    onnx_path, manifest_path = _write_export_contract(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=match):
        _validate_manifest(manifest_path, onnx_path, ImageShape(32, 64))


def test_manifest_rejects_consistently_wrong_input_dtype(tmp_path: Path):
    from onnx import TensorProto

    onnx_path, manifest_path = _write_export_contract(tmp_path, tensor_type=TensorProto.DOUBLE)
    with pytest.raises(ValueError, match="manifest input dtype"):
        _validate_manifest(manifest_path, onnx_path, ImageShape(32, 64))


@pytest.mark.parametrize("key", ["cal_a", "cal_b"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
        pytest.param(float("-inf"), id="-inf"),
    ],
)
def test_manifest_rejects_nonfinite_calibration(tmp_path: Path, key: str, value: float):
    import json

    onnx_path, manifest_path = _write_export_contract(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["calibration"][key] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"calibration {key} must be finite"):
        _validate_manifest(manifest_path, onnx_path, ImageShape(32, 64))
