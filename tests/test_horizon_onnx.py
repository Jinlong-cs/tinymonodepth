from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tinymonodepth.contracts import DEFAULT_DOCKER_IMAGE
from tinymonodepth.hashing import sha256_file
from tinymonodepth.quantization.compile_x5 import (
    HORIZON_V128_IMAGE_DIGEST,
    HORIZON_V128_VERSIONS,
    _compile_output_contract,
)
from tinymonodepth.quantization.verify_horizon_onnx import (
    EXPECTED_RAW_SHAPE,
    EXPECTED_SHAPE,
    PREPROCESS_PIPELINE,
    QUANTIZED_RAW_RANGE_TOLERANCE,
    _quantized_onnx_contract,
    bgr_to_nv12_bt601_video,
    nv12_to_yuv444_centered_int8,
    verify_horizon_onnx,
)


class _NodeArgument:
    def __init__(self, name: str, shape: list[int]) -> None:
        self.name = name
        self.shape = shape
        self.type = "tensor(float)"


class _FloatSession:
    def __init__(self, output: float | np.ndarray = 0.0) -> None:
        self.output = output

    def get_inputs(self):
        return [_NodeArgument("images", EXPECTED_SHAPE.as_nchw())]

    def get_outputs(self):
        return [_NodeArgument("log_depth", EXPECTED_RAW_SHAPE)]

    def run(self, output_names, input_info):
        assert output_names == ["log_depth"]
        assert input_info["images"].shape == tuple(EXPECTED_SHAPE.as_nchw())
        assert input_info["images"].dtype == np.float32
        if np.isscalar(self.output):
            return [
                np.full(EXPECTED_RAW_SHAPE, self.output, dtype=np.float32)
            ]
        return [np.asarray(self.output, dtype=np.float32).copy()]


class _FakeHorizonRuntime:
    def __init__(self, output: float | np.ndarray = 0.1) -> None:
        self.input_names = ["images", "log_depth_HzCalibration_y_scale"]
        self.input_shapes = [[1, 352, 640, 3], [1]]
        self.output_names = ["log_depth"]
        self.output = output

    def run_direct(self, output_names, input_info):
        assert output_names == ["log_depth"]
        assert set(input_info) == {
            "images",
            "log_depth_HzCalibration_y_scale",
        }
        assert input_info["images"].shape == (1, 352, 640, 3)
        assert input_info["images"].dtype == np.int8
        scale = input_info["log_depth_HzCalibration_y_scale"]
        assert scale.shape == (1,)
        assert scale.dtype == np.float32
        assert np.count_nonzero(scale) == 0
        if np.isscalar(self.output):
            return [
                np.full(EXPECTED_RAW_SHAPE, self.output, dtype=np.float32)
            ]
        return [np.asarray(self.output, dtype=np.float32).copy()]


def _write_float_onnx(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    pool = helper.make_node(
        "AveragePool", ["images"], ["pooled"], kernel_shape=[4, 4], strides=[4, 4]
    )
    mean = helper.make_node(
        "ReduceMean", ["pooled"], ["log_depth"], axes=[1], keepdims=1
    )
    graph = helper.make_graph(
        [pool, mean],
        "lowres-depth",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, EXPECTED_SHAPE.as_nchw()
            )
        ],
        [
            helper.make_tensor_value_info(
                "log_depth", TensorProto.FLOAT, EXPECTED_RAW_SHAPE
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.save(model, path)


def _write_quantized_onnx(path: Path, auxiliary_name: str) -> None:
    import onnx
    from onnx import TensorProto, helper

    cast = helper.make_node("Cast", ["images"], ["images_f"], to=TensorProto.FLOAT)
    transpose = helper.make_node(
        "Transpose", ["images_f"], ["images_nchw"], perm=[0, 3, 1, 2]
    )
    pool = helper.make_node(
        "AveragePool",
        ["images_nchw"],
        ["pooled"],
        kernel_shape=[4, 4],
        strides=[4, 4],
    )
    mean = helper.make_node(
        "ReduceMean", ["pooled"], ["log_depth"], axes=[1], keepdims=1
    )
    graph = helper.make_graph(
        [cast, transpose, pool, mean],
        "quantized-lowres-depth",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.INT8, [1, 352, 640, 3]
            ),
            helper.make_tensor_value_info(auxiliary_name, TensorProto.FLOAT, [1]),
        ],
        [
            helper.make_tensor_value_info(
                "log_depth", TensorProto.FLOAT, EXPECTED_RAW_SHAPE
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.save(model, path)


def _write_contracts(tmp_path: Path) -> dict[str, Path]:
    float_onnx = tmp_path / "model_lowres_352x640.onnx"
    _write_float_onnx(float_onnx)
    prefix = "model_lowres_352x640_bayese_640x352_nv12_bt601_video"
    quantized_onnx = tmp_path / f"{prefix}_quantized_model.onnx"
    _write_quantized_onnx(
        quantized_onnx, "log_depth_HzCalibration_y_scale"
    )
    compiled_bin = tmp_path / f"{prefix}.bin"
    compiled_bin.write_bytes(b"compiled-bin-test-identity")

    export_manifest = {
        "schema_version": 1,
        "profile": "lowres",
        "source_checkpoint_sha256": "0" * 64,
        "input": {
            "name": "images",
            "shape": EXPECTED_SHAPE.as_nchw(),
            "layout": "NCHW",
            "dtype": "FLOAT",
            "color": "RGB",
            "range": "0..1",
            "runtime_format": "NV12",
            "runtime_space_and_range": "bt601_video",
            "geometry": "identity 640x352; any resize must be recorded by consumer",
        },
        "output": {
            "name": "log_depth",
            "shape": EXPECTED_RAW_SHAPE,
            "layout": "NCHW",
            "dtype": "FLOAT",
            "meaning": "clamp(raw_log_depth, -4, 5)",
            "quantization": (
                "float ONNX; Horizon dtype/scale must be read from compiled tensor properties"
            ),
        },
        "calibration": {
            "cal_a": 2.0,
            "cal_b": -0.1,
            "formula": "exp(cal_a * log_depth + cal_b)",
            "log_clamp": [-4.0, 5.0],
            "resize": "bilinear align_corners=False",
        },
        "onnx": {"sha256": sha256_file(float_onnx)},
    }
    export_path = tmp_path / "model.export.json"
    export_path.write_text(json.dumps(export_manifest), encoding="utf-8")
    compile_manifest = {
        "schema_version": 1,
        "status": "compiled",
        "onnx": {"path": str(float_onnx), "sha256": sha256_file(float_onnx)},
        "export_manifest": str(export_path),
        "export_manifest_sha256": sha256_file(export_path),
        "export_profile": "lowres",
        "input": {
            "shape": EXPECTED_SHAPE.as_nchw(),
            "runtime_format": "NV12",
            "input_space_and_range": "bt601_video",
            "runtime_color_contract": "nv12_bt601_video",
            "producer_conversion": "BGR -> I420 -> NV12 (BT.601 video range)",
            "march": "bayes-e",
        },
        "output_contract": _compile_output_contract(
            export_manifest, EXPECTED_SHAPE
        ),
        "quantized": "int16",
        "quantization_policy": "all-int16-requested",
        "optimization": (
            "set_Softmax_input_int8,set_Softmax_output_int8,set_all_nodes_int16"
        ),
        "artifact_identity": {
            "prefix": prefix,
            "bin_filename": compiled_bin.name,
            "quantized_onnx_filename": quantized_onnx.name,
        },
        "docker_image": DEFAULT_DOCKER_IMAGE,
        "required_toolchain": {
            "image": DEFAULT_DOCKER_IMAGE,
            "image_digest": HORIZON_V128_IMAGE_DIGEST,
            "versions": HORIZON_V128_VERSIONS,
        },
        "outputs": {
            "bin": {"path": str(compiled_bin), "sha256": sha256_file(compiled_bin)},
            "quantized_onnx": {
                "path": str(quantized_onnx),
                "sha256": sha256_file(quantized_onnx),
            },
        },
    }
    compile_path = tmp_path / "compile_manifest.json"
    compile_path.write_text(json.dumps(compile_manifest), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    assert cv2.imwrite(
        str(images / "frame.png"), np.zeros((352, 640, 3), dtype=np.uint8)
    )
    return {
        "float": float_onnx,
        "quantized": quantized_onnx,
        "export": export_path,
        "compile": compile_path,
        "images": images,
    }


def _verify(
    paths: dict[str, Path],
    *,
    float_session: _FloatSession | None = None,
    horizon_runtime: _FakeHorizonRuntime | None = None,
    **kwargs,
):
    float_session = float_session or _FloatSession()
    horizon_runtime = horizon_runtime or _FakeHorizonRuntime()
    return verify_horizon_onnx(
        float_onnx=paths["float"],
        quantized_onnx=paths["quantized"],
        export_manifest_path=paths["export"],
        compile_manifest_path=paths["compile"],
        image_root=paths["images"],
        float_session_factory=lambda _path: float_session,
        horizon_runtime_factory=lambda _path: horizon_runtime,
        require_horizon_runtime=False,
        **kwargs,
    )


def test_bt601_video_preprocess_has_limited_range_black_and_white():
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    white = np.full((4, 4, 3), 255, dtype=np.uint8)

    black_tensor = nv12_to_yuv444_centered_int8(
        bgr_to_nv12_bt601_video(black), 4, 4
    )
    white_tensor = nv12_to_yuv444_centered_int8(
        bgr_to_nv12_bt601_video(white), 4, 4
    )

    assert black_tensor.shape == (1, 4, 4, 3)
    assert black_tensor.dtype == np.int8
    assert np.unique(black_tensor[..., 0]).tolist() == [-112]
    assert np.unique(black_tensor[..., 1:]).tolist() == [0]
    assert np.unique(white_tensor[..., 0]).tolist() == [107]
    assert np.unique(white_tensor[..., 1:]).tolist() == [0]


def test_horizon_parity_reports_raw_and_same_manifest_decoded_depth(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    report = _verify(paths, diagnostic=True)

    assert report["status"] == "diagnostic"
    assert report["profile"] == "lowres"
    assert report["sample_count"] == 1
    assert report["preprocessing"]["horizon"] == PREPROCESS_PIPELINE
    assert report["calibration"] == {
        "cal_a": 2.0,
        "cal_b": -0.1,
        "formula": "exp(cal_a * log_depth + cal_b)",
        "source": "export_manifest",
    }
    assert report["aggregate"]["raw_log_depth"]["mean_abs_error"] == pytest.approx(0.1)
    expected_depth_error = np.exp(0.1) - np.exp(-0.1)
    assert report["aggregate"]["decoded_metric_depth"]["mean_abs_error"] == pytest.approx(
        expected_depth_error, rel=1e-5
    )
    compiled_bin = report["artifacts"]["compiled_bin"]
    assert compiled_bin["sha256"] == sha256_file(compiled_bin["path"])


def test_horizon_parity_reports_small_quantized_raw_overshoot_without_clipping(
    tmp_path: Path,
):
    paths = _write_contracts(tmp_path)
    quantized_raw = np.zeros(EXPECTED_RAW_SHAPE, dtype=np.float32)
    quantized_raw.flat[0] = -4.0001
    quantized_raw.flat[1] = 5.00015

    report = _verify(
        paths,
        diagnostic=True,
        horizon_runtime=_FakeHorizonRuntime(quantized_raw),
    )

    expected_raw_mae = np.abs(quantized_raw.astype(np.float64)).mean()
    assert report["aggregate"]["raw_log_depth"][
        "mean_abs_error"
    ] == pytest.approx(expected_raw_mae)
    quantized_range = report["aggregate"]["quantized_raw_range"]
    assert quantized_range["minimum"] == pytest.approx(-4.0001)
    assert quantized_range["maximum"] == pytest.approx(5.00015)
    assert quantized_range["allowed_overshoot"] == pytest.approx(
        QUANTIZED_RAW_RANGE_TOLERANCE
    )
    assert quantized_range["overshoot"]["below_lower_count"] == 1
    assert quantized_range["overshoot"]["above_upper_count"] == 1
    assert quantized_range["overshoot"]["total_count"] == 2
    assert quantized_range["overshoot"]["max"] == pytest.approx(0.00015, rel=1e-2)
    assert report["samples"][0]["quantized_raw_range"] == quantized_range


def test_horizon_parity_rejects_quantized_raw_beyond_small_overshoot(tmp_path: Path):
    paths = _write_contracts(tmp_path)

    with pytest.raises(ValueError, match="quantized log_depth violates manifest"):
        _verify(
            paths,
            diagnostic=True,
            horizon_runtime=_FakeHorizonRuntime(5.0003),
        )


def test_horizon_parity_keeps_strict_float_raw_range_tolerance(tmp_path: Path):
    paths = _write_contracts(tmp_path)

    with pytest.raises(ValueError, match="float log_depth violates manifest"):
        _verify(
            paths,
            diagnostic=True,
            float_session=_FloatSession(5.00002),
        )


def test_horizon_parity_thresholds_are_explicit_and_fail_closed(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    with pytest.raises(ValueError, match="provide both"):
        _verify(paths)

    report = _verify(
        paths,
        max_raw_log_mae=0.05,
        max_depth_mae_m=0.1,
    )
    assert report["status"] == "failed"


def test_horizon_parity_rejects_color_contract_drift(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    export = json.loads(paths["export"].read_text(encoding="utf-8"))
    export["input"]["runtime_space_and_range"] = "regular"
    paths["export"].write_text(json.dumps(export), encoding="utf-8")

    with pytest.raises(ValueError, match="runtime space/range"):
        _verify(paths, diagnostic=True)


def test_horizon_parity_rejects_compile_color_contract_drift(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    compile_manifest = json.loads(paths["compile"].read_text(encoding="utf-8"))
    compile_manifest["input"]["runtime_color_contract"] = "nv12"
    paths["compile"].write_text(json.dumps(compile_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="compile input contract"):
        _verify(paths, diagnostic=True)


def test_horizon_parity_rejects_compiled_bin_hash_drift(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    compile_manifest = json.loads(paths["compile"].read_text(encoding="utf-8"))
    compile_manifest["outputs"]["bin"]["sha256"] = "0" * 64
    paths["compile"].write_text(json.dumps(compile_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="compiled BIN hash"):
        _verify(paths, diagnostic=True)


def test_horizon_parity_rejects_full_profile_manifest(tmp_path: Path):
    paths = _write_contracts(tmp_path)
    export = json.loads(paths["export"].read_text(encoding="utf-8"))
    export["profile"] = "full"
    paths["export"].write_text(json.dumps(export), encoding="utf-8")

    with pytest.raises(ValueError, match="export profile"):
        _verify(paths, diagnostic=True)


def test_quantized_onnx_rejects_unrecognized_auxiliary_input(tmp_path: Path):
    quantized = tmp_path / "quantized.onnx"
    _write_quantized_onnx(quantized, "unexpected_scale")

    with pytest.raises(ValueError, match="unsupported quantized ONNX auxiliary"):
        _quantized_onnx_contract(quantized)
