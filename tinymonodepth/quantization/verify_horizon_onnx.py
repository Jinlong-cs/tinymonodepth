from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_HEIGHT,
    DEFAULT_INPUT_SPACE_AND_RANGE,
    DEFAULT_WIDTH,
    ImageShape,
)
from ..hashing import sha256_file
from ..postprocess import decode_depth
from ..preprocess import image_paths, sample_paths
from .compile_x5 import (
    HORIZON_V128_IMAGE_DIGEST,
    HORIZON_V128_VERSIONS,
    RUNTIME_COLOR_CONTRACT,
    _compile_output_contract,
    _validate_manifest,
)

EXPECTED_SHAPE = ImageShape(DEFAULT_HEIGHT, DEFAULT_WIDTH)
EXPECTED_RAW_SHAPE = [1, 1, DEFAULT_HEIGHT // 4, DEFAULT_WIDTH // 4]
EXPECTED_DECODED_SHAPE = [1, 1, DEFAULT_HEIGHT, DEFAULT_WIDTH]
PREPROCESS_PIPELINE = "BGR -> I420 -> NV12 -> YUV444 -> subtract 128 -> NHWC int8"
FLOAT_RAW_RANGE_TOLERANCE = 1e-5
QUANTIZED_RAW_RANGE_TOLERANCE = 2e-4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare low-resolution float and Horizon-quantized YOLO26-Depth "
            "ONNX log_depth outputs inside the Horizon v1.2.8 container."
        )
    )
    parser.add_argument("--float-onnx", required=True)
    parser.add_argument("--quantized-onnx", required=True)
    parser.add_argument("--export-manifest", required=True)
    parser.add_argument("--compile-manifest", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--sample-num", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Fresh JSON report path.")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Record errors without declaring a parity pass/fail threshold.",
    )
    parser.add_argument(
        "--max-raw-log-mae",
        type=float,
        help="Required pooled raw log-depth MAE threshold unless --diagnostic is used.",
    )
    parser.add_argument(
        "--max-depth-mae-m",
        type=float,
        help="Required pooled decoded metric-depth MAE threshold unless --diagnostic is used.",
    )
    return parser


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{label} must contain a JSON object: {path}")
    return value


def _expect(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_export_manifest(path: Path, float_onnx: Path) -> dict[str, Any]:
    manifest = _load_json_object(path, "export manifest")
    _expect(manifest.get("profile"), "lowres", "export profile")
    _expect(
        manifest.get("input", {}).get("shape"),
        EXPECTED_SHAPE.as_nchw(),
        "export input shape",
    )
    validated = _validate_manifest(path, float_onnx, EXPECTED_SHAPE)
    calibration = validated.get("calibration", {})
    _expect(
        calibration.get("formula"),
        "exp(cal_a * log_depth + cal_b)",
        "export decode formula",
    )
    return validated


def _validate_compile_manifest(
    path: Path,
    float_onnx: Path,
    quantized_onnx: Path,
    export_manifest_path: Path,
    export_manifest: dict[str, Any],
) -> dict[str, Any]:
    manifest = _load_json_object(path, "compile manifest")
    _expect(manifest.get("schema_version"), 1, "compile manifest schema")
    _expect(manifest.get("status"), "compiled", "compile status")
    _expect(manifest.get("export_profile"), "lowres", "compile export profile")
    _expect(
        Path(str(manifest.get("export_manifest"))).name,
        export_manifest_path.name,
        "compile export manifest path",
    )
    _expect(
        Path(str(manifest.get("onnx", {}).get("path"))).name,
        float_onnx.name,
        "compile float ONNX path",
    )
    _expect(
        manifest.get("onnx", {}).get("sha256"),
        sha256_file(float_onnx),
        "compile float ONNX hash",
    )
    _expect(
        manifest.get("export_manifest_sha256"),
        sha256_file(export_manifest_path),
        "compile export manifest hash",
    )
    _expect(
        manifest.get("input"),
        {
            "shape": EXPECTED_SHAPE.as_nchw(),
            "runtime_format": "NV12",
            "input_space_and_range": DEFAULT_INPUT_SPACE_AND_RANGE,
            "runtime_color_contract": RUNTIME_COLOR_CONTRACT,
            "producer_conversion": "BGR -> I420 -> NV12 (BT.601 video range)",
            "march": "bayes-e",
        },
        "compile input contract",
    )
    _expect(
        manifest.get("output_contract"),
        _compile_output_contract(export_manifest, EXPECTED_SHAPE),
        "compile output contract",
    )
    _expect(manifest.get("quantized"), "int16", "compile quantization request")
    _expect(
        manifest.get("quantization_policy"),
        "all-int16-requested",
        "compile quantization policy",
    )
    _expect(
        manifest.get("optimization"),
        "set_Softmax_input_int8,set_Softmax_output_int8,set_all_nodes_int16",
        "compile optimization directives",
    )
    prefix = (
        f"{float_onnx.stem}_bayese_{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}_"
        f"{RUNTIME_COLOR_CONTRACT}"
    )
    expected_identity = {
        "prefix": prefix,
        "bin_filename": f"{prefix}.bin",
        "quantized_onnx_filename": f"{prefix}_quantized_model.onnx",
    }
    _expect(
        manifest.get("artifact_identity"),
        expected_identity,
        "compile artifact identity",
    )
    _expect(manifest.get("docker_image"), DEFAULT_DOCKER_IMAGE, "compile Docker image")
    _expect(
        manifest.get("required_toolchain"),
        {
            "image": DEFAULT_DOCKER_IMAGE,
            "image_digest": HORIZON_V128_IMAGE_DIGEST,
            "versions": HORIZON_V128_VERSIONS,
        },
        "required Horizon toolchain",
    )
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise TypeError("compiled manifest has no outputs object")
    quantized = outputs.get("quantized_onnx")
    if not isinstance(quantized, dict):
        raise TypeError("compiled manifest has no quantized ONNX output")
    _expect(
        Path(str(quantized.get("path"))).name,
        expected_identity["quantized_onnx_filename"],
        "quantized ONNX filename",
    )
    _expect(
        quantized.get("sha256"),
        sha256_file(quantized_onnx),
        "quantized ONNX hash",
    )
    compiled_bin = outputs.get("bin")
    if not isinstance(compiled_bin, dict):
        raise TypeError("compiled manifest has no BIN output")
    _expect(
        Path(str(compiled_bin.get("path"))).name,
        expected_identity["bin_filename"],
        "compiled BIN filename",
    )
    compiled_bin_path = Path(str(compiled_bin.get("path"))).resolve()
    if not compiled_bin_path.is_file():
        raise FileNotFoundError(f"compiled BIN output is missing: {compiled_bin_path}")
    if not _valid_sha256(compiled_bin.get("sha256")):
        raise ValueError("compiled manifest BIN SHA-256 is invalid")
    _expect(
        compiled_bin.get("sha256"),
        sha256_file(compiled_bin_path),
        "compiled BIN hash",
    )
    return manifest


def _tensor_shape(value_info: Any, label: str) -> list[int]:
    shape = []
    for dimension in value_info.type.tensor_type.shape.dim:
        value = int(dimension.dim_value)
        if value <= 0:
            raise ValueError(f"{label} contains a dynamic or invalid dimension")
        shape.append(value)
    return shape


def _tensor_spec(value_info: Any, label: str) -> dict[str, Any]:
    import onnx

    return {
        "name": value_info.name,
        "shape": _tensor_shape(value_info, label),
        "dtype": onnx.TensorProto.DataType.Name(
            value_info.type.tensor_type.elem_type
        ),
    }


def _quantized_onnx_contract(path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    initializer_names = {value.name for value in model.graph.initializer}
    inputs = [
        _tensor_spec(value, f"quantized input {value.name}")
        for value in model.graph.input
        if value.name not in initializer_names
    ]
    outputs = [
        _tensor_spec(value, f"quantized output {value.name}")
        for value in model.graph.output
    ]
    image_inputs = [value for value in inputs if value["name"] == "images"]
    if len(image_inputs) != 1:
        raise ValueError(
            f"quantized ONNX requires exactly one images input, got {image_inputs}"
        )
    _expect(
        image_inputs[0],
        {
            "name": "images",
            "shape": [1, DEFAULT_HEIGHT, DEFAULT_WIDTH, 3],
            "dtype": "INT8",
        },
        "quantized images input",
    )
    calibration_inputs = []
    for value in inputs:
        if value["name"] == "images":
            continue
        if "HzCalibration" not in value["name"] or value["dtype"] != "FLOAT":
            raise ValueError(f"unsupported quantized ONNX auxiliary input: {value}")
        calibration_inputs.append(value)
    _expect(
        outputs,
        [{"name": "log_depth", "shape": EXPECTED_RAW_SHAPE, "dtype": "FLOAT"}],
        "quantized ONNX outputs",
    )
    return {
        "inputs": inputs,
        "output": outputs[0],
        "calibration_inputs": calibration_inputs,
    }


def bgr_to_nv12_bt601_video(image_bgr: np.ndarray) -> np.ndarray:
    import cv2

    image = np.asarray(image_bgr)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"BGR input must be uint8 HWC3, got {image.dtype} {image.shape}")
    height, width = image.shape[:2]
    if height % 2 or width % 2:
        raise ValueError(f"NV12 requires even image dimensions, got {width}x{height}")
    area = height * width
    i420 = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    nv12 = np.empty(area * 3 // 2, dtype=np.uint8)
    nv12[:area] = i420[:area]
    u_plane = i420[area : area + area // 4]
    v_plane = i420[area + area // 4 :]
    nv12[area::2] = u_plane
    nv12[area + 1 :: 2] = v_plane
    return nv12


def nv12_to_yuv444_centered_int8(
    nv12: np.ndarray, height: int, width: int
) -> np.ndarray:
    import cv2

    flat = np.asarray(nv12)
    area = height * width
    if flat.dtype != np.uint8 or flat.shape != (area * 3 // 2,):
        raise ValueError(
            f"NV12 must be flat uint8 with {area * 3 // 2} values, "
            f"got {flat.dtype} {flat.shape}"
        )
    y_plane = flat[:area].reshape(height, width)
    u_plane = flat[area::2].reshape(height // 2, width // 2)
    v_plane = flat[area + 1 :: 2].reshape(height // 2, width // 2)
    u_full = cv2.resize(
        u_plane, (width, height), interpolation=cv2.INTER_NEAREST
    )
    v_full = cv2.resize(
        v_plane, (width, height), interpolation=cv2.INTER_NEAREST
    )
    yuv444 = np.stack((y_plane, u_full, v_full), axis=-1).astype(np.int16)
    return (yuv444 - 128).astype(np.int8)[None]


def preprocess_horizon_bgr(image_bgr: np.ndarray) -> np.ndarray:
    _expect(
        list(image_bgr.shape),
        [DEFAULT_HEIGHT, DEFAULT_WIDTH, 3],
        "source BGR image shape",
    )
    nv12 = bgr_to_nv12_bt601_video(image_bgr)
    return nv12_to_yuv444_centered_int8(
        nv12, DEFAULT_HEIGHT, DEFAULT_WIDTH
    )


def preprocess_float_bgr(image_bgr: np.ndarray) -> np.ndarray:
    import cv2

    _expect(
        list(image_bgr.shape),
        [DEFAULT_HEIGHT, DEFAULT_WIDTH, 3],
        "source BGR image shape",
    )
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)[None] / 255.0


def _read_bgr(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to decode image: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"decoded image must be uint8 BGR: {path}")
    _expect(
        list(image.shape),
        [DEFAULT_HEIGHT, DEFAULT_WIDTH, 3],
        f"image shape for {path}",
    )
    return image


def _normalize_shape(value: Any, label: str) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a fixed shape, got {value!r}")
    result = []
    for dimension in value:
        if isinstance(dimension, bool):
            raise TypeError(f"{label} contains an invalid dimension: {dimension!r}")
        try:
            parsed = int(dimension)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} contains a dynamic or invalid dimension: {dimension!r}"
            ) from exc
        if parsed <= 0 or str(dimension).strip() in {"?", "None", ""}:
            raise ValueError(
                f"{label} contains a dynamic or invalid dimension: {dimension!r}"
            )
        result.append(parsed)
    return result


def _validate_float_session(session: Any) -> None:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("float ONNX Runtime must expose exactly one input and output")
    _expect(inputs[0].name, "images", "float runtime input name")
    _expect(inputs[0].type, "tensor(float)", "float runtime input dtype")
    _expect(
        _normalize_shape(inputs[0].shape, "float runtime input shape"),
        EXPECTED_SHAPE.as_nchw(),
        "float runtime input shape",
    )
    _expect(outputs[0].name, "log_depth", "float runtime output name")
    _expect(outputs[0].type, "tensor(float)", "float runtime output dtype")
    _expect(
        _normalize_shape(outputs[0].shape, "float runtime output shape"),
        EXPECTED_RAW_SHAPE,
        "float runtime output shape",
    )


def _validate_horizon_runtime(
    runtime: Any,
    quantized_contract: dict[str, Any],
    require_horizon_runtime: bool,
) -> None:
    runtime_class = type(runtime)
    if require_horizon_runtime and (
        runtime_class.__module__ != "horizon_tc_ui.hb_onnxruntime"
        or runtime_class.__name__ != "HB_ONNXRuntime"
    ):
        raise ValueError(
            "quantized ONNX must run through "
            "horizon_tc_ui.hb_onnxruntime.HB_ONNXRuntime"
        )
    names = list(runtime.input_names)
    shapes = list(runtime.input_shapes)
    if len(names) != len(shapes) or len(names) != len(set(names)):
        raise ValueError("HB_ONNXRuntime reported inconsistent input names/shapes")
    runtime_specs = {
        name: _normalize_shape(shape, f"Horizon runtime input {name}")
        for name, shape in zip(names, shapes, strict=True)
    }
    graph_specs = {
        value["name"]: value["shape"] for value in quantized_contract["inputs"]
    }
    _expect(runtime_specs, graph_specs, "Horizon runtime input contract")
    _expect(list(runtime.output_names), ["log_depth"], "Horizon runtime outputs")
    if not callable(getattr(runtime, "run_direct", None)):
        raise TypeError("HB_ONNXRuntime has no callable run_direct")


def _make_float_session(path: Path) -> Any:
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _make_horizon_runtime(path: Path) -> Any:
    try:
        from horizon_tc_ui.hb_onnxruntime import HB_ONNXRuntime
    except ImportError as exc:
        raise RuntimeError(
            "HB_ONNXRuntime is unavailable; run this command inside the pinned "
            "Horizon v1.2.8 toolchain container"
        ) from exc
    return HB_ONNXRuntime(model_file=str(path), input_batch=1)


def _run_float(session: Any, tensor: np.ndarray) -> np.ndarray:
    outputs = session.run(["log_depth"], {"images": tensor})
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
        raise ValueError("float ONNX Runtime returned an unexpected output collection")
    return np.asarray(outputs[0])


def _run_horizon(
    runtime: Any,
    tensor: np.ndarray,
    quantized_contract: dict[str, Any],
) -> np.ndarray:
    feeds = {"images": tensor}
    for value in quantized_contract["calibration_inputs"]:
        feeds[value["name"]] = np.zeros(value["shape"], dtype=np.float32)
    outputs = runtime.run_direct(output_names=["log_depth"], input_info=feeds)
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
        raise ValueError("HB_ONNXRuntime returned an unexpected output collection")
    return np.asarray(outputs[0])


def _raw_range_diagnostics(
    output: np.ndarray,
    manifest: dict[str, Any],
    tolerance: float,
) -> dict[str, Any]:
    array = np.asarray(output, dtype=np.float64)
    lower, upper = (
        float(value) for value in manifest["calibration"]["log_clamp"]
    )
    below = lower - array[array < lower]
    above = array[array > upper] - upper
    max_below = float(below.max()) if below.size else 0.0
    max_above = float(above.max()) if above.size else 0.0
    return {
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "manifest_log_clamp": [lower, upper],
        "allowed_overshoot": float(tolerance),
        "overshoot": {
            "below_lower_count": int(below.size),
            "above_upper_count": int(above.size),
            "total_count": int(below.size + above.size),
            "max_below_lower": max_below,
            "max_above_upper": max_above,
            "max": max(max_below, max_above),
        },
    }


def _validate_raw_output(
    output: np.ndarray,
    manifest: dict[str, Any],
    label: str,
    *,
    tolerance: float,
) -> np.ndarray:
    array = np.asarray(output)
    _expect(list(array.shape), EXPECTED_RAW_SHAPE, f"{label} shape")
    if array.dtype != np.float32:
        raise ValueError(f"{label} dtype must be float32, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains non-finite values")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"{label} range tolerance must be finite and non-negative")
    diagnostics = _raw_range_diagnostics(array, manifest, tolerance)
    if diagnostics["overshoot"]["max"] > tolerance:
        raise ValueError(
            f"{label} violates manifest log clamp "
            f"{diagnostics['manifest_log_clamp']}: "
            f"[{diagnostics['minimum']}, {diagnostics['maximum']}], "
            f"allowed overshoot {tolerance}"
        )
    return array


def _comparison(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    _expect(list(actual.shape), list(reference.shape), "comparison tensor shape")
    reference64 = reference.astype(np.float64, copy=False)
    actual64 = actual.astype(np.float64, copy=False)
    difference = np.abs(reference64 - actual64)
    relative = difference / np.maximum(np.abs(reference64), 1e-6)
    return {
        "count": int(difference.size),
        "max_abs_error": float(difference.max()),
        "mean_abs_error": float(difference.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "mean_relative_error": float(relative.mean()),
        "finite": bool(np.isfinite(actual64).all()),
    }


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _validate_thresholds(
    diagnostic: bool,
    max_raw_log_mae: float | None,
    max_depth_mae_m: float | None,
) -> dict[str, float] | None:
    values = (max_raw_log_mae, max_depth_mae_m)
    if diagnostic:
        if any(value is not None for value in values):
            raise ValueError("--diagnostic cannot be combined with parity thresholds")
        return None
    if any(value is None for value in values):
        raise ValueError(
            "provide both --max-raw-log-mae and --max-depth-mae-m, "
            "or explicitly use --diagnostic"
        )
    parsed = {
        "max_raw_log_mae": float(max_raw_log_mae),
        "max_depth_mae_m": float(max_depth_mae_m),
    }
    if any(not math.isfinite(value) or value < 0.0 for value in parsed.values()):
        raise ValueError("parity thresholds must be finite and non-negative")
    return parsed


def verify_horizon_onnx(
    float_onnx: str | Path,
    quantized_onnx: str | Path,
    export_manifest_path: str | Path,
    compile_manifest_path: str | Path,
    image_root: str | Path,
    sample_num: int = 8,
    seed: int = 42,
    diagnostic: bool = False,
    max_raw_log_mae: float | None = None,
    max_depth_mae_m: float | None = None,
    float_session_factory: Callable[[Path], Any] = _make_float_session,
    horizon_runtime_factory: Callable[[Path], Any] = _make_horizon_runtime,
    require_horizon_runtime: bool = True,
) -> dict[str, Any]:
    thresholds = _validate_thresholds(
        diagnostic, max_raw_log_mae, max_depth_mae_m
    )
    if sample_num <= 0:
        raise ValueError("sample_num must be positive")
    float_path = Path(float_onnx).resolve()
    quantized_path = Path(quantized_onnx).resolve()
    export_path = Path(export_manifest_path).resolve()
    compile_path = Path(compile_manifest_path).resolve()
    for label, path in (
        ("float ONNX", float_path),
        ("quantized ONNX", quantized_path),
        ("export manifest", export_path),
        ("compile manifest", compile_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing {label}: {path}")

    export_manifest = _validate_export_manifest(export_path, float_path)
    compile_manifest = _validate_compile_manifest(
        compile_path,
        float_path,
        quantized_path,
        export_path,
        export_manifest,
    )
    quantized_contract = _quantized_onnx_contract(quantized_path)
    selected = sample_paths(image_paths(image_root), sample_num, seed=seed)
    float_session = float_session_factory(float_path)
    horizon_runtime = horizon_runtime_factory(quantized_path)
    _validate_float_session(float_session)
    _validate_horizon_runtime(
        horizon_runtime, quantized_contract, require_horizon_runtime
    )

    sample_reports = []
    float_raw_results = []
    quantized_raw_results = []
    float_depth_results = []
    quantized_depth_results = []
    for index, path in enumerate(selected):
        image = _read_bgr(path)
        float_input = preprocess_float_bgr(image)
        horizon_input = preprocess_horizon_bgr(image)
        float_raw = _validate_raw_output(
            _run_float(float_session, float_input),
            export_manifest,
            f"sample {index} float log_depth",
            tolerance=FLOAT_RAW_RANGE_TOLERANCE,
        )
        quantized_raw = _validate_raw_output(
            _run_horizon(horizon_runtime, horizon_input, quantized_contract),
            export_manifest,
            f"sample {index} quantized log_depth",
            tolerance=QUANTIZED_RAW_RANGE_TOLERANCE,
        )
        float_depth = decode_depth(float_raw, export_manifest)
        quantized_depth = decode_depth(quantized_raw, export_manifest)
        _expect(
            list(float_depth.shape),
            EXPECTED_DECODED_SHAPE,
            f"sample {index} decoded float depth shape",
        )
        raw_comparison = _comparison(float_raw, quantized_raw)
        depth_comparison = _comparison(float_depth, quantized_depth)
        sample_reports.append(
            {
                "index": index,
                "image": {"path": str(path.resolve()), "sha256": sha256_file(path)},
                "inputs": {
                    "float_rgb_nchw_sha256": _array_sha256(float_input),
                    "horizon_yuv444_nhwc_int8_sha256": _array_sha256(
                        horizon_input
                    ),
                },
                "raw_log_depth": raw_comparison,
                "quantized_raw_range": _raw_range_diagnostics(
                    quantized_raw,
                    export_manifest,
                    QUANTIZED_RAW_RANGE_TOLERANCE,
                ),
                "decoded_metric_depth": depth_comparison,
            }
        )
        float_raw_results.append(float_raw)
        quantized_raw_results.append(quantized_raw)
        float_depth_results.append(float_depth)
        quantized_depth_results.append(quantized_depth)

    float_raw_aggregate = np.concatenate(float_raw_results)
    quantized_raw_aggregate = np.concatenate(quantized_raw_results)
    raw_aggregate = _comparison(float_raw_aggregate, quantized_raw_aggregate)
    depth_aggregate = _comparison(
        np.concatenate(float_depth_results),
        np.concatenate(quantized_depth_results),
    )
    if thresholds is None:
        status = "diagnostic"
    else:
        status = (
            "passed"
            if raw_aggregate["mean_abs_error"] <= thresholds["max_raw_log_mae"]
            and depth_aggregate["mean_abs_error"]
            <= thresholds["max_depth_mae_m"]
            else "failed"
        )

    runtime_class = type(horizon_runtime)
    compiled_bin = compile_manifest["outputs"]["bin"]
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "profile": "lowres",
        "sample_count": len(selected),
        "seed": seed,
        "preprocessing": {
            "float": "BGR -> RGB -> NCHW float32 -> divide by 255",
            "horizon": PREPROCESS_PIPELINE,
            "runtime_format": "NV12",
            "input_space_and_range": DEFAULT_INPUT_SPACE_AND_RANGE,
            "geometry": "identity 640x352",
        },
        "calibration": {
            "cal_a": float(export_manifest["calibration"]["cal_a"]),
            "cal_b": float(export_manifest["calibration"]["cal_b"]),
            "formula": export_manifest["calibration"]["formula"],
            "source": "export_manifest",
        },
        "artifacts": {
            "float_onnx": {"path": str(float_path), "sha256": sha256_file(float_path)},
            "quantized_onnx": {
                "path": str(quantized_path),
                "sha256": sha256_file(quantized_path),
            },
            "export_manifest": {
                "path": str(export_path),
                "sha256": sha256_file(export_path),
            },
            "compile_manifest": {
                "path": str(compile_path),
                "sha256": sha256_file(compile_path),
            },
            "compiled_bin": compiled_bin,
        },
        "runtime": {
            "implementation": f"{runtime_class.__module__}.{runtime_class.__name__}",
            "required_container_image": DEFAULT_DOCKER_IMAGE,
            "required_container_digest": HORIZON_V128_IMAGE_DIGEST,
            "required_versions": HORIZON_V128_VERSIONS,
            "compile_manifest_image": compile_manifest["docker_image"],
        },
        "contracts": {
            "float_input": {
                "name": "images",
                "shape": EXPECTED_SHAPE.as_nchw(),
                "dtype": "FLOAT",
                "color": "RGB",
                "range": "0..1",
            },
            "quantized_input": {
                "name": "images",
                "shape": [1, DEFAULT_HEIGHT, DEFAULT_WIDTH, 3],
                "dtype": "INT8",
                "color": "YUV444 derived from NV12",
                "range": "uint8 planes centered by subtracting 128",
            },
            "raw_output": {
                "name": "log_depth",
                "shape": EXPECTED_RAW_SHAPE,
                "dtype": "FLOAT",
            },
            "decoded_output": {
                "name": "depth",
                "shape": EXPECTED_DECODED_SHAPE,
                "dtype": "FLOAT",
                "units": "metres",
            },
        },
        "thresholds": thresholds,
        "aggregate": {
            "raw_log_depth": raw_aggregate,
            "quantized_raw_range": _raw_range_diagnostics(
                quantized_raw_aggregate,
                export_manifest,
                QUANTIZED_RAW_RANGE_TOLERANCE,
            ),
            "decoded_metric_depth": depth_aggregate,
        },
        "samples": sample_reports,
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"report path must be fresh: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            dir=path.parent,
            delete=False,
        ) as temporary:
            json.dump(report, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"report path must be fresh: {output}")
    report = verify_horizon_onnx(
        float_onnx=args.float_onnx,
        quantized_onnx=args.quantized_onnx,
        export_manifest_path=args.export_manifest,
        compile_manifest_path=args.compile_manifest,
        image_root=args.images,
        sample_num=args.sample_num,
        seed=args.seed,
        diagnostic=args.diagnostic,
        max_raw_log_mae=args.max_raw_log_mae,
        max_depth_mae_m=args.max_depth_mae_m,
    )
    _write_report(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
