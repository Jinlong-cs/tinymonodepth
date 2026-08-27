from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ..contracts import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_HEIGHT,
    DEFAULT_INPUT_SPACE_AND_RANGE,
    DEFAULT_WIDTH,
    ImageShape,
    parse_imgsz,
)
from ..export_onnx import _onnx_contract
from ..hashing import sha256_file
from ..preprocess import image_paths, sample_paths
from .calibration import write_calibration_tensors
from .config import optimization_directives, write_config

RUNTIME_COLOR_CONTRACT = f"nv12_{DEFAULT_INPUT_SPACE_AND_RANGE}"
HORIZON_V128_IMAGE_DIGEST = "sha256:e1957f66891442f9598e9c894962ff7614e2961ff4fee9e043ed0de28a4862e8"
HORIZON_V128_VERSIONS = {
    "hb_mapper": "1.24.3",
    "hbdk": "3.49.15",
    "hbrt": "3.15.55.0",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and run Horizon RDK X5 PTQ/compile for YOLO26-Depth.")
    parser.add_argument("--workspace", default=".", help="Host root mounted at /workspace.")
    parser.add_argument("--onnx", required=True, help="Static float ONNX path under --workspace.")
    parser.add_argument(
        "--export-manifest",
        required=True,
        help="Required export manifest used to validate ONNX identity and full/lowres tensor semantics.",
    )
    parser.add_argument("--cal-images", help="Calibration image directory or one image path.")
    parser.add_argument("--cal-list", help="Text file containing one calibration image path per line.")
    parser.add_argument("--cal-sample-num", type=int, default=128)
    parser.add_argument("--cal-seed", type=int, default=42)
    parser.add_argument("--preprocess", choices=("identity", "resize", "letterbox"), default="identity")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[DEFAULT_HEIGHT, DEFAULT_WIDTH])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--quantized",
        choices=("int16", "int8"),
        default="int16",
        help="PTQ request; int16 means all-int16-requested, not guaranteed all-int16 placement.",
    )
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--optimize-level", default="O3")
    parser.add_argument("--prepare-only", action="store_true", help="Generate config/tensors without invoking Docker.")
    parser.add_argument("--keep-workspace", action="store_true", help="Retained for CLI compatibility; workspace is kept.")
    return parser


def _under(path: Path, root: Path, label: str) -> Path:
    path = path.resolve()
    root = root.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be under workspace {root}: {path}") from exc
    return path


def _container_path(path: Path, workspace: Path) -> str:
    return "/workspace/" + path.relative_to(workspace).as_posix()


def _read_calibration_list(path: Path) -> list[Path]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            entries.append(candidate.resolve())
    if not entries:
        raise ValueError(f"calibration list is empty: {path}")
    return entries


def _select_images(args, workspace: Path) -> list[Path]:
    if bool(args.cal_images) == bool(args.cal_list):
        raise ValueError("provide exactly one of --cal-images or --cal-list")
    paths = _read_calibration_list(Path(args.cal_list).resolve()) if args.cal_list else image_paths(args.cal_images)
    paths = [path.resolve() for path in paths]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        _under(path, workspace, "calibration image")
    return sample_paths(paths, args.cal_sample_num, seed=args.cal_seed)


def _validate_manifest(manifest_path: Path, onnx_path: Path, shape: ImageShape) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported export manifest schema: {manifest.get('schema_version')}")
    profile = manifest.get("profile")
    if profile not in {"full", "lowres"}:
        raise ValueError(f"unsupported export profile: {profile}")

    input_shape, output_shape, input_type, output_type = _onnx_contract(onnx_path)
    expected_output_shape = (
        [1, 1, shape.height, shape.width]
        if profile == "full"
        else [1, 1, shape.height // 4, shape.width // 4]
    )
    expected_output_name = "depth" if profile == "full" else "log_depth"
    expected_output_meaning = (
        "positive depth in model units"
        if profile == "full"
        else "clamp(raw_log_depth, -4, 5)"
    )
    import onnx

    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    checks = {
        "ONNX hash": (manifest.get("onnx", {}).get("sha256"), sha256_file(onnx_path)),
        "manifest input name": (manifest.get("input", {}).get("name"), "images"),
        "actual input name": (graph.input[0].name, "images"),
        "manifest input shape": (manifest.get("input", {}).get("shape"), shape.as_nchw()),
        "actual input shape": (input_shape, shape.as_nchw()),
        "input layout": (manifest.get("input", {}).get("layout"), "NCHW"),
        "manifest input dtype": (manifest.get("input", {}).get("dtype"), "FLOAT"),
        "actual input dtype": (input_type, "FLOAT"),
        "input color": (manifest.get("input", {}).get("color"), "RGB"),
        "input range": (manifest.get("input", {}).get("range"), "0..1"),
        "runtime format": (manifest.get("input", {}).get("runtime_format"), "NV12"),
        "runtime space/range": (
            manifest.get("input", {}).get("runtime_space_and_range"),
            DEFAULT_INPUT_SPACE_AND_RANGE,
        ),
        "input geometry": (
            manifest.get("input", {}).get("geometry"),
            "identity 640x352; any resize must be recorded by consumer",
        ),
        "output name": (manifest.get("output", {}).get("name"), expected_output_name),
        "actual output name": (graph.output[0].name, expected_output_name),
        "output shape": (manifest.get("output", {}).get("shape"), expected_output_shape),
        "actual output shape": (output_shape, expected_output_shape),
        "output layout": (manifest.get("output", {}).get("layout"), "NCHW"),
        "manifest output dtype": (manifest.get("output", {}).get("dtype"), "FLOAT"),
        "actual output dtype": (output_type, "FLOAT"),
        "output meaning": (
            manifest.get("output", {}).get("meaning"),
            expected_output_meaning,
        ),
        "output quantization": (
            manifest.get("output", {}).get("quantization"),
            "float ONNX; Horizon dtype/scale must be read from compiled tensor properties",
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"export manifest {label} mismatch: expected {expected!r}, got {actual!r}")

    checkpoint_sha256 = manifest.get("source_checkpoint_sha256", "")
    if len(checkpoint_sha256) != 64 or any(character not in "0123456789abcdef" for character in checkpoint_sha256):
        raise ValueError("export manifest has no valid source checkpoint SHA-256")
    calibration = manifest.get("calibration", {})
    calibration_values = {}
    for key in ("cal_a", "cal_b"):
        try:
            value = float(calibration[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"export manifest has no valid calibration {key}") from exc
        if not math.isfinite(value):
            raise ValueError(f"export manifest calibration {key} must be finite")
        calibration_values[key] = value
    if calibration_values["cal_a"] <= 0.0:
        raise ValueError("export manifest calibration cal_a must be positive")
    expected_formula = (
        "exp(cal_a * log_depth + cal_b)"
        if profile == "lowres"
        else "already applied in graph"
    )
    if calibration.get("formula") != expected_formula:
        raise ValueError(
            f"{profile} export manifest must record calibration formula "
            f"{expected_formula!r}"
        )
    if calibration.get("log_clamp") != [-4.0, 5.0]:
        raise ValueError(
            f"{profile} export manifest must record log_clamp [-4.0, 5.0]"
        )
    if profile == "lowres":
        if calibration.get("resize") != "bilinear align_corners=False":
            raise ValueError("lowres export manifest must record bilinear align_corners=False")
    elif calibration.get("resize") != "none; graph output is full resolution":
        raise ValueError(
            "full export manifest must record no host resize because graph output is full resolution"
        )
    return manifest


def _find_artifact(root: Path, suffix: str, expected: Path) -> Path | None:
    if expected.is_file():
        return expected
    candidates = sorted(path for path in root.rglob(f"*{suffix}") if path.is_file())
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(f"multiple compiler artifacts match {suffix}: {candidates}")
    return None


def _compile_output_contract(export_data: dict, shape: ImageShape) -> dict:
    profile = export_data["profile"]
    calibration = export_data["calibration"]
    raw_output = export_data["output"]
    if profile == "lowres":
        decode = {
            "formula": "exp(cal_a * log_depth + cal_b)",
            "cal_a": float(calibration["cal_a"]),
            "cal_b": float(calibration["cal_b"]),
            "log_clamp": [-4.0, 5.0],
            "resize": "bilinear align_corners=False",
        }
    else:
        decode = {
            "formula": "identity; calibration already applied in graph",
            "cal_a": float(calibration["cal_a"]),
            "cal_b": float(calibration["cal_b"]),
            "log_clamp": None,
            "resize": "none; graph output is full resolution",
        }
    return {
        "profile": profile,
        "raw": {
            "name": raw_output["name"],
            "shape": raw_output["shape"],
            "layout": raw_output["layout"],
            "dtype": raw_output["dtype"],
            "meaning": raw_output.get("meaning"),
        },
        "decode": decode,
        "decoded": {
            "name": "depth",
            "shape": [1, 1, shape.height, shape.width],
            "layout": "NCHW",
            "dtype": "FLOAT",
            "semantics": "metric_depth_meters",
        },
    }


def compile_x5(
    workspace: str | Path,
    onnx: str | Path,
    output_dir: str | Path,
    shape: ImageShape,
    export_manifest: str | Path,
    cal_images: str | Path | None = None,
    cal_list: str | Path | None = None,
    cal_sample_num: int = 128,
    cal_seed: int = 42,
    preprocess: str = "identity",
    quantized: str = "int16",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    jobs: int = 8,
    optimize_level: str = "O3",
    prepare_only: bool = False,
) -> dict:
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise FileNotFoundError(workspace)
    onnx_path = _under(Path(onnx), workspace, "ONNX")
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = workspace / output_path
    output_path = output_path.resolve()
    _under(output_path, workspace, "output directory")
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"output directory must be new or empty: {output_path}")
    manifest_path = _under(Path(export_manifest), workspace, "export manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    export_data = _validate_manifest(manifest_path, onnx_path, shape)
    image_args = argparse.Namespace(cal_images=cal_images, cal_list=cal_list, cal_sample_num=cal_sample_num, cal_seed=cal_seed)
    selected = _select_images(image_args, workspace)
    output_path.mkdir(parents=True, exist_ok=True)
    workspace_dir = output_path / ".compile_workspace"
    calibration_dir = workspace_dir / "calibration_data"
    compiler_output_dir = workspace_dir / "bpu_model_output"
    tensors, _calibration_data = write_calibration_tensors(
        selected,
        calibration_dir,
        shape,
        preprocess=preprocess,
        manifest_path=output_path / "calibration_manifest.json",
    )
    compiler_output_dir.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"{onnx_path.stem}_bayese_{shape.width}x{shape.height}_"
        f"{RUNTIME_COLOR_CONTRACT}"
    )
    config_path = output_path / "config.yaml"
    write_config(
        config_path,
        onnx_model=_container_path(onnx_path, workspace),
        cal_data_dir=_container_path(calibration_dir, workspace),
        working_dir=_container_path(compiler_output_dir, workspace),
        output_model_file_prefix=prefix,
        jobs=jobs,
        optimize_level=optimize_level,
        quantized=quantized,
    )
    mapper_command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{workspace}:/workspace",
        "-w",
        "/workspace",
        docker_image,
        "bash",
        "-lc",
        "cd " + shlex.quote(_container_path(workspace_dir, workspace)) + " && hb_mapper makertbin --config "
        + shlex.quote(_container_path(config_path, workspace))
        + " --model-type onnx",
    ]
    checker_command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{workspace}:/workspace",
        "-w",
        "/workspace",
        docker_image,
        "hb_mapper",
        "checker",
        "--model-type",
        "onnx",
        "--model",
        _container_path(onnx_path, workspace),
        "--march",
        "bayes-e",
    ]
    compile_manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "prepared" if prepare_only else "pending",
        "workspace": str(workspace),
        "onnx": {"path": str(onnx_path), "sha256": sha256_file(onnx_path)},
        "export_manifest": str(manifest_path),
        "export_manifest_sha256": sha256_file(manifest_path),
        "export_profile": export_data["profile"],
        "input": {
            "shape": shape.as_nchw(),
            "runtime_format": "NV12",
            "input_space_and_range": DEFAULT_INPUT_SPACE_AND_RANGE,
            "runtime_color_contract": RUNTIME_COLOR_CONTRACT,
            "producer_conversion": "BGR -> I420 -> NV12 (BT.601 video range)",
            "march": "bayes-e",
        },
        "output_contract": _compile_output_contract(export_data, shape),
        "artifact_identity": {
            "prefix": prefix,
            "bin_filename": f"{prefix}.bin",
            "quantized_onnx_filename": f"{prefix}_quantized_model.onnx",
        },
        "quantized": quantized,
        "quantization_policy": "all-int16-requested" if quantized == "int16" else "default-int8-requested",
        "optimization": optimization_directives(quantized),
        "docker_image": docker_image,
        "required_toolchain": {
            "image": DEFAULT_DOCKER_IMAGE,
            "image_digest": HORIZON_V128_IMAGE_DIGEST,
            "versions": HORIZON_V128_VERSIONS,
        },
        "execution": {
            "mode": "prepare-only" if prepare_only else "managed-docker",
            "status_authority": "compile_x5.py",
        },
        "calibration": {
            "count": len(tensors),
            "seed": cal_seed,
            "requested_count": cal_sample_num,
            "preprocess": preprocess,
            "manifest": str(output_path / "calibration_manifest.json"),
            "manifest_sha256": sha256_file(output_path / "calibration_manifest.json"),
        },
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "commands": {"checker": checker_command, "mapper": mapper_command},
    }
    manifest_output = output_path / "compile_manifest.json"
    manifest_output.write_text(json.dumps(compile_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Prepared checker command:")
    print(shlex.join(checker_command))
    print("Prepared mapper command:")
    print(shlex.join(mapper_command))
    if prepare_only:
        return compile_manifest

    checker = subprocess.run(checker_command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    checker_log = output_path / "hb_mapper_checker.log"
    checker_log.write_text(checker.stdout, encoding="utf-8")
    if checker.returncode:
        raise subprocess.CalledProcessError(checker.returncode, checker_command, output=checker.stdout)
    mapper = subprocess.run(mapper_command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    mapper_log = output_path / "hb_mapper_makertbin.log"
    mapper_log.write_text(mapper.stdout, encoding="utf-8")
    if mapper.returncode:
        raise subprocess.CalledProcessError(mapper.returncode, mapper_command, output=mapper.stdout)
    expected_bin = compiler_output_dir / f"{prefix}.bin"
    output_bin = _find_artifact(compiler_output_dir, ".bin", expected_bin)
    if output_bin is None:
        raise FileNotFoundError(f"Horizon compiler produced no .bin under {compiler_output_dir}")
    final_bin = output_path / output_bin.name
    output_bin.replace(final_bin)
    quantized_onnx = _find_artifact(compiler_output_dir, "_quantized_model.onnx", compiler_output_dir / f"{prefix}_quantized_model.onnx")
    final_quantized = None
    if quantized_onnx:
        final_quantized = output_path / quantized_onnx.name
        quantized_onnx.replace(final_quantized)
    compile_manifest["status"] = "compiled"
    compile_manifest["outputs"] = {
        "bin": {"path": str(final_bin), "sha256": sha256_file(final_bin)},
        "quantized_onnx": {"path": str(final_quantized), "sha256": sha256_file(final_quantized)} if final_quantized else None,
    }
    compile_manifest["logs"] = {
        "checker": {"path": str(checker_log), "sha256": sha256_file(checker_log)},
        "mapper": {"path": str(mapper_log), "sha256": sha256_file(mapper_log)},
    }
    compile_manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest_output.write_text(json.dumps(compile_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return compile_manifest


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    shape = parse_imgsz(args.imgsz)
    result = compile_x5(
        workspace=args.workspace,
        onnx=args.onnx,
        output_dir=args.output_dir,
        shape=shape,
        export_manifest=args.export_manifest,
        cal_images=args.cal_images,
        cal_list=args.cal_list,
        cal_sample_num=args.cal_sample_num,
        cal_seed=args.cal_seed,
        preprocess=args.preprocess,
        quantized=args.quantized,
        docker_image=args.docker_image,
        jobs=args.jobs,
        optimize_level=args.optimize_level,
        prepare_only=args.prepare_only,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
