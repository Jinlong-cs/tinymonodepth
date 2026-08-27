from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ..contracts import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    ImageShape,
    parse_imgsz,
)
from ..hashing import sha256_file
from ..preprocess import image_paths, sample_paths
from .calibration import write_calibration_tensors
from .config import write_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and run Horizon RDK X5 PTQ/compile for YOLO26-Depth.")
    parser.add_argument("--workspace", default=".", help="Host root mounted at /workspace.")
    parser.add_argument("--onnx", required=True, help="Static float ONNX path under --workspace.")
    parser.add_argument("--export-manifest", help="Export manifest used to validate profile and shape.")
    parser.add_argument("--cal-images", help="Calibration image directory or one image path.")
    parser.add_argument("--cal-list", help="Text file containing one calibration image path per line.")
    parser.add_argument("--cal-sample-num", type=int, default=128)
    parser.add_argument("--cal-seed", type=int, default=42)
    parser.add_argument("--preprocess", choices=("identity", "resize", "letterbox"), default="identity")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[DEFAULT_HEIGHT, DEFAULT_WIDTH])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--quantized", choices=("int16", "int8"), default="int16")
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


def _validate_manifest(manifest_path: Path | None, onnx_path: Path, shape: ImageShape) -> dict | None:
    if manifest_path is None:
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["onnx"]["sha256"] != sha256_file(onnx_path):
        raise ValueError("ONNX hash does not match export manifest")
    if manifest["input"]["shape"] != shape.as_nchw():
        raise ValueError("compile image size does not match export manifest")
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


def compile_x5(
    workspace: str | Path,
    onnx: str | Path,
    output_dir: str | Path,
    shape: ImageShape,
    export_manifest: str | Path | None = None,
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
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(export_manifest).resolve() if export_manifest else None
    if manifest_path:
        _under(manifest_path, workspace, "export manifest")
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
    export_data = _validate_manifest(manifest_path, onnx_path, shape)
    image_args = argparse.Namespace(cal_images=cal_images, cal_list=cal_list, cal_sample_num=cal_sample_num, cal_seed=cal_seed)
    selected = _select_images(image_args, workspace)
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
    prefix = f"{onnx_path.stem}_bayese_{shape.width}x{shape.height}_nv12"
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
        "export_manifest": str(manifest_path) if manifest_path else None,
        "export_profile": export_data.get("profile") if export_data else None,
        "input": {"shape": shape.as_nchw(), "runtime_format": "NV12", "march": "bayes-e"},
        "quantized": quantized,
        "docker_image": docker_image,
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
