from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .diagnostics import STAGE_A_DATA_YAML_SHA256
from .hashing import sha256_file

OFFICIAL_SHA256 = "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9"
EPOCH_SHA256 = {
    0: "41f3e4fa90c4bb7145154437f8dd77f228e0dd1a89d43a1b8f68f40ba2f9a817",
    17: "1177f5b932ee6fd15d86726fd6e1d6431ddb0eef44cb6fcaed3ca97e2eae6fed",
    32: "a5a816e45e2fcbfb12d92614153b4b9e32515863cf1edf885589c24bbe8adfc8",
    99: "53a2abc6fad10702865d2745616f555e1a3cad577847ade75a1e9f7d32f7661c",
}
SURFACE_GEOMETRY = {
    "native": (352, 640),
    "rect-letterbox": (448, 768),
    "scale-fill": (768, 768),
}
SURFACE_BATCH = {"native": 32, "rect-letterbox": 16, "scale-fill": 8}
DEPTH_BUCKET_LABELS = ("(0.2,2]m", "(2,5]m", "(5,8]m")
TRAIN_COUNT = 256
VAL_COUNT = 768


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    path: Path
    sha256: str
    calibration_mode: str


@dataclass(frozen=True)
class StageAConfig:
    data: Path
    official: Path
    weights_dir: Path
    output_dir: Path
    device: str = "0"


def checkpoint_specs(official: str | Path, weights_dir: str | Path) -> list[CheckpointSpec]:
    official_path = Path(official).resolve()
    root = Path(weights_dir).resolve()
    specs = [
        CheckpointSpec("official-stored", official_path, OFFICIAL_SHA256, "stored"),
        CheckpointSpec("official-identity", official_path, OFFICIAL_SHA256, "identity"),
    ]
    specs.extend(
        CheckpointSpec(f"epoch{epoch}-identity", root / f"epoch{epoch}.pt", digest, "identity")
        for epoch, digest in EPOCH_SHA256.items()
    )
    return specs


def _verify_inputs(config: StageAConfig, specs: Sequence[CheckpointSpec]) -> None:
    data = config.data.resolve()
    if not data.is_file():
        raise FileNotFoundError(data)
    if sha256_file(data) != STAGE_A_DATA_YAML_SHA256:
        raise ValueError(f"dataset YAML SHA mismatch: {data}")
    for spec in specs:
        if not spec.path.is_file():
            raise FileNotFoundError(spec.path)
        actual = sha256_file(spec.path)
        if actual != spec.sha256:
            raise ValueError(f"checkpoint SHA mismatch for {spec.name}: got {actual}, expected {spec.sha256}")


def _git_state(root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty_output = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if dirty_output:
        raise RuntimeError("Stage A runner refuses a dirty source checkout")
    return {"root": str(root), "commit": commit, "dirty": False}


def _gpu_compute_apps() -> list[str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _assert_gpu_free(reader: Callable[[], list[str]] = _gpu_compute_apps) -> None:
    apps = reader()
    if apps:
        raise RuntimeError(f"GPU ownership conflict; refusing launch: {apps}")


@contextmanager
def _exclusive_gpu_lock(device: str):
    """Hold a process-scoped advisory lock to prevent two task-owned runners racing."""
    safe_device = "".join(character if character.isalnum() else "_" for character in device)
    lock_path = Path(f"/tmp/tinymonodepth-stage-a-gpu-{safe_device}.lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another Stage A runner owns {lock_path}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started_at={_utc_now()}\n")
        handle.flush()
        yield str(lock_path)


def _run_cell(command: list[str], log_path: Path, env: dict[str, str]) -> dict[str, Any]:
    started_at = _utc_now()
    with log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
    result = {
        "command": command,
        "started_at": started_at,
        "completed_at": _utc_now(),
        "exit_code": completed.returncode,
        "log": str(log_path),
        "log_sha256": sha256_file(log_path),
    }
    _write_json(log_path.with_suffix(".exit.json"), result)
    if completed.returncode != 0:
        raise RuntimeError(f"diagnostic cell failed with exit {completed.returncode}: {' '.join(command)}")
    return result


def _cell_name(config_name: str, surface: str, split: str) -> str:
    suffix = "train256" if split == "train" else "val768"
    return f"{config_name}__{surface}__{suffix}"


def run_matrix(
    config: StageAConfig,
    *,
    gpu_reader: Callable[[], list[str]] = _gpu_compute_apps,
) -> dict[str, Any]:
    """Run all 36 Stage A cells sequentially in fresh process boundaries."""
    specs = checkpoint_specs(config.official, config.weights_dir)
    _verify_inputs(config, specs)
    source_root = Path(__file__).resolve().parents[1]
    git = _git_state(source_root)
    destination = config.output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    runs = destination / "runs"
    logs = destination / "logs"
    meta = destination / "meta"
    for path in (runs, logs, meta):
        path.mkdir()

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": _utc_now(),
        "matrix_shape": {"checkpoint_calibration_configs": 6, "surfaces": 3, "splits": 2, "cells": 36},
        "source": git,
        "python": {"executable": sys.executable, "version": sys.version, "platform": platform.platform()},
        "dataset": {"path": str(config.data.resolve()), "sha256": STAGE_A_DATA_YAML_SHA256},
        "checkpoints": [
            {**asdict(spec), "path": str(spec.path)} for spec in specs
        ],
        "surfaces": {name: {"input_hw": list(hw), "batch": SURFACE_BATCH[name]} for name, hw in SURFACE_GEOMETRY.items()},
        "device": config.device,
        "cells": [],
    }
    manifest_path = meta / "stage-a-manifest.json"
    _write_json(manifest_path, manifest)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": config.device,
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
        }
    )
    evaluator = source_root / "evaluate_diagnostics.py"
    try:
        with _exclusive_gpu_lock(config.device) as lock_path:
            manifest["gpu_lock"] = lock_path
            _write_json(manifest_path, manifest)
            for spec in specs:
                for surface, batch in SURFACE_BATCH.items():
                    _assert_gpu_free(gpu_reader)
                    train_name = _cell_name(spec.name, surface, "train")
                    train_out = runs / train_name
                    train_command = [
                    sys.executable,
                    str(evaluator),
                    str(spec.path),
                    "--data",
                    str(config.data.resolve()),
                    "--output-dir",
                    str(train_out),
                    "--split",
                    "train",
                    "--surface",
                    surface,
                    "--calibration-mode",
                    spec.calibration_mode,
                    "--device",
                    "0",
                    "--batch",
                    str(batch),
                    "--train256",
                    ]
                    train_result = _run_cell(train_command, logs / f"{train_name}.log", env)
                    manifest["cells"].append({"name": train_name, **train_result})
                    _write_json(manifest_path, manifest)

                    _assert_gpu_free(gpu_reader)
                    val_name = _cell_name(spec.name, surface, "val")
                    val_out = runs / val_name
                    val_command = [
                    sys.executable,
                    str(evaluator),
                    str(spec.path),
                    "--data",
                    str(config.data.resolve()),
                    "--output-dir",
                    str(val_out),
                    "--split",
                    "val",
                    "--surface",
                    surface,
                    "--calibration-mode",
                    spec.calibration_mode,
                    "--device",
                    "0",
                    "--batch",
                    str(batch),
                    "--diagnostic-log-affine-from",
                    str(train_out / "diagnostics.json"),
                    ]
                    val_result = _run_cell(val_command, logs / f"{val_name}.log", env)
                    manifest["cells"].append({"name": val_name, **val_result})
                    _write_json(manifest_path, manifest)

            aggregate = aggregate_matrix(runs, specs, destination)
            manifest["status"] = "completed"
            manifest["completed_at"] = _utc_now()
            manifest["aggregate"] = aggregate
            _write_json(manifest_path, manifest)
            hash_manifest = meta / "stage-a-artifacts.sha256"
            lines = []
            for artifact in sorted(path for path in destination.rglob("*") if path.is_file() and path != hash_manifest):
                lines.append(f"{sha256_file(artifact)}  {artifact.relative_to(destination)}")
            hash_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failed_at"] = _utc_now()
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_json(manifest_path, manifest)
        raise


def _finite_metrics(metrics: dict[str, Any], label: str) -> None:
    for key in ("epe_m", "rmse_m", "abs_rel", "delta1", "delta2", "delta3", "signed_bias_m", "scale_ratio", "coverage"):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} has non-finite {key}: {value!r}")


def _validate_border(diagnostics: dict[str, Any], label: str) -> None:
    raw = diagnostics["raw_primary"]
    disjoint = diagnostics["border_error"]["disjoint"]
    if sum(region["pixel_count"] for region in disjoint.values()) != raw["pixel_count"]:
        raise ValueError(f"{label} border pixel counts do not partition raw pixels")
    for contribution in ("sae_contribution", "sse_contribution"):
        total = sum(float(region[contribution]) for region in disjoint.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"{label} border {contribution} sums to {total}")


def _validate_tails(diagnostics: dict[str, Any], label: str) -> None:
    distribution = diagnostics["prediction_distribution"]
    denominator = distribution["valid_prediction_count"]
    for key, count in distribution["tail_counts"].items():
        fraction = distribution["tail_fractions"][key]
        expected = count / denominator if denominator else None
        if expected is None or not math.isclose(float(fraction), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label} tail identity failed for {key}")


def _validate_saturation(diagnostics: dict[str, Any], label: str) -> None:
    grid = diagnostics["raw_logit_saturation"]["true_head_grid"]
    finite = grid["finite_count"]
    if finite <= 0 or grid["total_count"] < finite:
        raise ValueError(f"{label} invalid raw-logit counts")
    for count_key, fraction_key in (
        ("le_neg4_count", "le_neg4_fraction"),
        ("ge_5_count", "ge_5_fraction"),
        ("decoded_exp5_proxy_count", "decoded_exp5_proxy_fraction"),
    ):
        expected = grid[count_key] / finite
        if not math.isclose(float(grid[fraction_key]), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label} saturation identity failed for {fraction_key}")


def _validate_buckets(diagnostics: dict[str, Any], label: str) -> None:
    buckets = diagnostics.get("depth_buckets")
    if not isinstance(buckets, dict) or set(buckets) != set(DEPTH_BUCKET_LABELS):
        raise ValueError(f"{label} missing frozen depth buckets")
    raw_count = diagnostics["raw_primary"]["pixel_count"]
    bucket_count = sum(buckets[name]["raw_primary"]["pixel_count"] for name in DEPTH_BUCKET_LABELS)
    if bucket_count != raw_count:
        raise ValueError(f"{label} depth buckets count {bucket_count} != raw {raw_count}")


def _load_cells(runs: Path) -> dict[tuple[str, str, str], tuple[Path, dict[str, Any]]]:
    cells: dict[tuple[str, str, str], tuple[Path, dict[str, Any]]] = {}
    for path in sorted(runs.glob("*/diagnostics.json")):
        parts = path.parent.name.split("__")
        if len(parts) != 3 or parts[2] not in {"train256", "val768"}:
            raise ValueError(f"unexpected Stage A cell directory: {path.parent.name}")
        split = "train" if parts[2] == "train256" else "val"
        key = (parts[0], parts[1], split)
        if key in cells:
            raise ValueError(f"duplicate Stage A cell: {key}")
        cells[key] = (path, json.loads(path.read_text(encoding="utf-8")))
    return cells


def _summary_row(
    config_name: str,
    surface: str,
    split: str,
    path: Path,
    report: dict[str, Any],
) -> dict[str, Any]:
    diagnostics = report["diagnostics"]
    raw = diagnostics["raw_primary"]["pixel_pooled"]
    distribution = diagnostics["prediction_distribution"]
    quantiles = distribution["quantiles"]["values_m"]
    saturation = diagnostics["raw_logit_saturation"]["true_head_grid"]
    cumulative = diagnostics["border_error"]["cumulative"]
    external = diagnostics.get("diagnostic_external_scale_only_calibration")
    fit = diagnostics["scale_only_log_calibration_fit"]["fit"]
    row: dict[str, Any] = {
        "config": config_name,
        "surface": surface,
        "split": split,
        "diagnostics_json": str(path),
        "diagnostics_sha256": sha256_file(path),
        "checkpoint_sha256": report["checkpoint"]["sha256"],
        "calibration_mode": report["protocol"]["calibration_mode"],
        "image_count": diagnostics["raw_primary"]["image_count"],
        "pixel_count": diagnostics["raw_primary"]["pixel_count"],
        "input_hw": "x".join(str(value) for value in report["surface"]["observed_geometries"][0]["input_hw"]),
        **{f"raw_{key}": raw[key] for key in ("epe_m", "rmse_m", "abs_rel", "delta1", "delta2", "delta3", "signed_bias_m", "scale_ratio", "coverage")},
        **{f"pred_{key}_m": quantiles.get(key) for key in ("p1", "p5", "p50", "p95", "p99", "p99.9")},
        **{f"pred_{key}_fraction": value for key, value in distribution["tail_fractions"].items()},
        "raw_le_neg4_fraction": saturation["le_neg4_fraction"],
        "raw_ge_5_fraction": saturation["ge_5_fraction"],
        "decoded_exp5_proxy_fraction": saturation["decoded_exp5_proxy_fraction"],
        **{
            f"border_within_{width}_{kind}_contribution": cumulative[f"within_{width}_px"][f"{kind}_contribution"]
            for width in (4, 8, 16, 32)
            for kind in ("sae", "sse")
        },
        "clip_epe_m": diagnostics["diagnostic_clip_0p2_8m"]["pixel_pooled"]["epe_m"],
        "median_align_epe_m": diagnostics["diagnostic_per_image_median_alignment"]["metrics"]["pixel_pooled"]["epe_m"],
        "fit_b": fit["b"],
        "fit_scale": fit["multiplicative_scale"],
        "external_scale_epe_m": external["metrics"]["pixel_pooled"]["epe_m"] if external else None,
        "external_scale_improvement": (
            1.0 - external["metrics"]["pixel_pooled"]["epe_m"] / raw["epe_m"] if external else None
        ),
        "per_scene_json": json.dumps(report["per_scene"], sort_keys=True, separators=(",", ":")),
        "depth_buckets_json": json.dumps(diagnostics["depth_buckets"], sort_keys=True, separators=(",", ":")),
    }
    return row


def _scene_scale_improvements(report: dict[str, Any]) -> dict[str, float]:
    improvements = {}
    for scene, diagnostics in report["per_scene"].items():
        raw = diagnostics["raw_primary"]["pixel_pooled"]["epe_m"]
        external = diagnostics["diagnostic_external_scale_only_calibration"]["metrics"]["pixel_pooled"]["epe_m"]
        improvements[scene] = 1.0 - external / raw
    return improvements


def _decision(cells: dict[tuple[str, str, str], tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    configs = sorted({key[0] for key in cells})
    per_config: dict[str, Any] = {}
    for config_name in configs:
        surfaces: dict[str, Any] = {}
        for surface in SURFACE_GEOMETRY:
            train = cells[(config_name, surface, "train")][1]
            val = cells[(config_name, surface, "val")][1]
            train_epe = train["diagnostics"]["raw_primary"]["pixel_pooled"]["epe_m"]
            val_epe = val["diagnostics"]["raw_primary"]["pixel_pooled"]["epe_m"]
            tails = val["diagnostics"]["prediction_distribution"]["tail_fractions"]
            border_sse = val["diagnostics"]["border_error"]["cumulative"]["within_32_px"]["sse_contribution"]
            external_epe = val["diagnostics"]["diagnostic_external_scale_only_calibration"]["metrics"]["pixel_pooled"]["epe_m"]
            scene_improvements = _scene_scale_improvements(val)
            overall_improvement = 1.0 - external_epe / val_epe
            surfaces[surface] = {
                "train256_raw_epe_m": train_epe,
                "val768_raw_epe_m": val_epe,
                "val_to_train_epe_ratio": val_epe / train_epe,
                "train_val_generalization_problem": val_epe / train_epe > 2.0,
                "pred_gt_8m_fraction": tails["gt_8m"],
                "border_within_32px_sse_fraction": border_sse,
                "tail_or_border": tails["gt_8m"] > 0.0 or border_sse > 0.50,
                "external_scale_epe_m": external_epe,
                "external_scale_improvement": overall_improvement,
                "external_scale_scene_improvements": scene_improvements,
                "retain_global_scale_route": overall_improvement >= 0.40
                and all(value >= 0.40 for value in scene_improvements.values()),
            }
        native = surfaces["native"]["val768_raw_epe_m"]
        native_rect_ratio = native / surfaces["rect-letterbox"]["val768_raw_epe_m"]
        native_scale_fill_ratio = native / surfaces["scale-fill"]["val768_raw_epe_m"]
        per_config[config_name] = {
            "surfaces": surfaces,
            "native_to_rect_epe_ratio": native_rect_ratio,
            "native_to_scale_fill_epe_ratio": native_scale_fill_ratio,
            "native_vs_rect_resolution_problem": native_rect_ratio > 1.25,
            "native_vs_scale_fill_resolution_problem": native_scale_fill_ratio > 1.25,
        }

    val_candidates = [
        (
            cells[(config_name, surface, "val")][1]["diagnostics"]["raw_primary"]["pixel_pooled"]["epe_m"],
            config_name,
            surface,
        )
        for config_name in configs
        for surface in SURFACE_GEOMETRY
    ]
    best_epe, best_config, best_surface = min(val_candidates)
    best = per_config[best_config]
    best_surface_signals = best["surfaces"][best_surface]
    if best["native_vs_rect_resolution_problem"] or best["native_vs_scale_fill_resolution_problem"]:
        focus = "input_resolution_or_preprocessing"
    elif best_surface_signals["tail_or_border"]:
        focus = "head_range_or_input_geometry"
    elif best_surface_signals["train_val_generalization_problem"]:
        focus = "effective_data_diversity_or_cross_scene_generalization"
    else:
        focus = "head_loss_or_preprocessing"
    return {
        "schema_version": 1,
        "thresholds": {
            "tail": "pred_gt_8m_fraction > 0",
            "border": "within_32_px_sse_contribution > 0.50",
            "resolution": "native/matched raw EPE > 1.25",
            "generalization": "val raw EPE / train256 raw EPE > 2.0",
            "retain_global_scale": "overall and every unseen val scene EPE improvement >= 0.40",
        },
        "per_config": per_config,
        "best_raw_val_cell": {"config": best_config, "surface": best_surface, "raw_epe_m": best_epe},
        "recommended_stage_b_focus": focus,
        "primary_metric_note": "All routing uses raw, unaligned, unclipped finite-positive metric depth.",
    }


def aggregate_matrix(
    runs: str | Path,
    specs: Sequence[CheckpointSpec],
    output_dir: str | Path,
) -> dict[str, Any]:
    runs_path = Path(runs).resolve()
    destination = Path(output_dir).resolve()
    cells = _load_cells(runs_path)
    expected = {
        (spec.name, surface, split)
        for spec in specs
        for surface in SURFACE_GEOMETRY
        for split in ("train", "val")
    }
    if set(cells) != expected:
        raise ValueError(f"Stage A matrix identity mismatch: missing={sorted(expected-set(cells))} extra={sorted(set(cells)-expected)}")
    spec_by_name = {spec.name: spec for spec in specs}
    subset_hashes = set()
    rows = []
    train_scenes: dict[tuple[str, str], set[str]] = {}
    for key in sorted(cells):
        config_name, surface, split = key
        path, report = cells[key]
        spec = spec_by_name[config_name]
        diagnostics = report["diagnostics"]
        label = "/".join(key)
        if report["dataset"]["split"] != split or report["dataset"]["yaml_sha256"] != STAGE_A_DATA_YAML_SHA256:
            raise ValueError(f"{label} dataset identity/split mismatch")
        if report["checkpoint"]["sha256"] != spec.sha256:
            raise ValueError(f"{label} checkpoint SHA mismatch")
        if report["protocol"]["calibration_mode"] != spec.calibration_mode:
            raise ValueError(f"{label} calibration mode mismatch")
        if report["surface"]["name"] != surface:
            raise ValueError(f"{label} surface mismatch")
        geometries = report["surface"]["observed_geometries"]
        expected_count = TRAIN_COUNT if split == "train" else VAL_COUNT
        if diagnostics["raw_primary"]["image_count"] != expected_count:
            raise ValueError(f"{label} image count mismatch")
        if len(geometries) != 1 or tuple(geometries[0]["input_hw"]) != SURFACE_GEOMETRY[surface] or geometries[0]["count"] != expected_count:
            raise ValueError(f"{label} observed input geometry mismatch: {geometries}")
        _finite_metrics(diagnostics["raw_primary"]["pixel_pooled"], label)
        _validate_border(diagnostics, label)
        _validate_tails(diagnostics, label)
        _validate_saturation(diagnostics, label)
        _validate_buckets(diagnostics, label)
        scenes = set(report["per_scene"])
        if split == "train":
            subset = report.get("subset")
            if not isinstance(subset, dict) or subset.get("selected_count") != TRAIN_COUNT:
                raise ValueError(f"{label} missing train256 subset")
            subset_hashes.add(subset["selection_sha256"])
            train_scenes[(config_name, surface)] = scenes
        else:
            if report.get("subset") is not None:
                raise ValueError(f"{label} val must be full, not subset")
            overlap = train_scenes[(config_name, surface)] & scenes
            if overlap:
                raise ValueError(f"{label} train/val scene leakage: {sorted(overlap)}")
            provenance = diagnostics["diagnostic_external_scale_only_calibration"]["provenance"]
            _finite_metrics(
                diagnostics["diagnostic_external_scale_only_calibration"]["metrics"]["pixel_pooled"],
                f"{label}/external-scale",
            )
            for bucket_name in DEPTH_BUCKET_LABELS:
                external_bucket = diagnostics["depth_buckets"][bucket_name][
                    "diagnostic_external_scale_only_calibration"
                ]
                if external_bucket is None:
                    raise ValueError(f"{label} missing external-scale depth bucket {bucket_name}")
            train_path = cells[(config_name, surface, "train")][0]
            if provenance["sha256"] != sha256_file(train_path):
                raise ValueError(f"{label} external calibration source SHA mismatch")
            if provenance["checkpoint_sha256"] != spec.sha256 or provenance["surface"] != surface or provenance["calibration_mode"] != spec.calibration_mode:
                raise ValueError(f"{label} external calibration provenance mismatch")
        rows.append(_summary_row(config_name, surface, split, path, report))
    if len(subset_hashes) != 1:
        raise ValueError(f"train256 selection differs across matrix cells: {sorted(subset_hashes)}")

    matrix_csv = destination / "matrix.csv"
    with matrix_csv.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matrix_json = destination / "matrix.json"
    _write_json(matrix_json, {"schema_version": 1, "cell_count": len(rows), "train256_selection_sha256": next(iter(subset_hashes)), "rows": rows})
    decision = _decision(cells)
    decision_path = destination / "decision.json"
    _write_json(decision_path, decision)
    return {
        "cell_count": len(rows),
        "matrix_csv": str(matrix_csv),
        "matrix_csv_sha256": sha256_file(matrix_csv),
        "matrix_json": str(matrix_json),
        "matrix_json_sha256": sha256_file(matrix_json),
        "decision_json": str(decision_path),
        "decision_json_sha256": sha256_file(decision_path),
        "recommended_stage_b_focus": decision["recommended_stage_b_focus"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and aggregate the frozen 36-cell YOLO26-Depth Stage A matrix.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest = run_matrix(
        StageAConfig(
            data=args.data,
            official=args.official,
            weights_dir=args.weights_dir,
            output_dir=args.output_dir,
            device=args.device,
        )
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
