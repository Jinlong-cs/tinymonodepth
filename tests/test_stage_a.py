import json
from pathlib import Path

import pytest

from tinymonodepth.diagnostics import STAGE_A_DATA_YAML_SHA256
from tinymonodepth.hashing import sha256_file
from tinymonodepth.stage_a import (
    DEPTH_BUCKET_LABELS,
    SURFACE_GEOMETRY,
    CheckpointSpec,
    aggregate_matrix,
)


def _metrics(epe: float) -> dict:
    return {
        "epe_m": epe,
        "rmse_m": epe * 2,
        "abs_rel": epe / 4,
        "delta1": 0.5,
        "delta2": 0.7,
        "delta3": 0.8,
        "signed_bias_m": epe / 2,
        "scale_ratio": 1.2,
        "coverage": 1.0,
    }


def _metric_report(epe: float, image_count: int, pixel_count: int) -> dict:
    return {
        "image_count": image_count,
        "pixel_count": pixel_count,
        "pixel_pooled": _metrics(epe),
        "per_image": _metrics(epe),
    }


def _diagnostics(epe: float, image_count: int, *, external: bool) -> dict:
    pixel_count = 300
    raw = _metric_report(epe, image_count, pixel_count)
    external_report = _metric_report(epe * 0.5, image_count, pixel_count) if external else None
    disjoint = {
        name: {
            "pixel_count": 60,
            "epe_m": epe,
            "rmse_m": epe * 2,
            "sae_m": 60 * epe,
            "sse_m2": 60 * epe * epe,
            "sae_contribution": 0.2,
            "sse_contribution": 0.2,
        }
        for name in ("0_to_4_px", "4_to_8_px", "8_to_16_px", "16_to_32_px", "interior_ge_32_px")
    }
    buckets = {
        name: {
            "raw_primary": _metric_report(epe, image_count, 100),
            "diagnostic_external_scale_only_calibration": (
                _metric_report(epe * 0.5, image_count, 100) if external else None
            ),
        }
        for name in DEPTH_BUCKET_LABELS
    }
    diagnostics = {
        "raw_primary": raw,
        "diagnostic_clip_0p2_8m": _metric_report(epe * 0.8, image_count, pixel_count),
        "diagnostic_per_image_median_alignment": {
            "metrics": _metric_report(epe * 0.7, image_count, pixel_count),
            "scales": {"image_count": image_count, "mean": 1.0, "min": 1.0, "max": 1.0},
        },
        "prediction_distribution": {
            "valid_prediction_count": 100,
            "tail_counts": {"gt_8m": 0, "gt_20m": 0, "gt_100m": 0},
            "tail_fractions": {"gt_8m": 0.0, "gt_20m": 0.0, "gt_100m": 0.0},
            "quantiles": {
                "values_m": {"p1": 1.0, "p5": 1.2, "p50": 3.0, "p95": 7.0, "p99": 8.0, "p99.9": 9.0}
            },
        },
        "raw_logit_saturation": {
            "true_head_grid": {
                "total_count": 100,
                "finite_count": 100,
                "le_neg4_count": 0,
                "le_neg4_fraction": 0.0,
                "ge_5_count": 1,
                "ge_5_fraction": 0.01,
                "decoded_exp5_proxy_count": 1,
                "decoded_exp5_proxy_fraction": 0.01,
            }
        },
        "border_error": {
            "disjoint": disjoint,
            "cumulative": {
                "within_4_px": {"sae_contribution": 0.2, "sse_contribution": 0.2},
                "within_8_px": {"sae_contribution": 0.4, "sse_contribution": 0.4},
                "within_16_px": {"sae_contribution": 0.6, "sse_contribution": 0.6},
                "within_32_px": {"sae_contribution": 0.8, "sse_contribution": 0.8},
            },
        },
        "depth_buckets": buckets,
        "scale_only_log_calibration_fit": {
            "fit": {"a": 1.0, "b": -0.1, "multiplicative_scale": 0.9048}
        },
    }
    if external:
        diagnostics["diagnostic_external_scale_only_calibration"] = {
            "a": 1.0,
            "b": -0.1,
            "metrics": external_report,
            "provenance": {},
        }
    return diagnostics


def _report(
    spec: CheckpointSpec,
    surface: str,
    split: str,
    epe: float,
    train_json: Path | None,
) -> dict:
    is_train = split == "train"
    image_count = 256 if is_train else 768
    diagnostics = _diagnostics(epe, image_count, external=not is_train)
    if not is_train:
        diagnostics["diagnostic_external_scale_only_calibration"]["provenance"] = {
            "sha256": sha256_file(train_json),
            "checkpoint_sha256": spec.sha256,
            "surface": surface,
            "calibration_mode": spec.calibration_mode,
        }
    scene_names = ("train-a", "train-b", "train-c") if is_train else ("val-a", "val-b")
    per_scene = {}
    for scene in scene_names:
        per_scene[scene] = {
            "raw_primary": _metric_report(epe, image_count, 100),
        }
        if not is_train:
            per_scene[scene]["diagnostic_external_scale_only_calibration"] = {
                "metrics": _metric_report(epe * 0.5, image_count, 100)
            }
    return {
        "checkpoint": {"path": str(spec.path), "sha256": spec.sha256},
        "dataset": {"split": split, "yaml_sha256": STAGE_A_DATA_YAML_SHA256},
        "surface": {
            "name": surface,
            "observed_geometries": [{"count": image_count, "input_hw": list(SURFACE_GEOMETRY[surface])}],
        },
        "protocol": {"calibration_mode": spec.calibration_mode},
        "diagnostics": diagnostics,
        "per_scene": per_scene,
        "subset": (
            {"selected_count": 256, "selection_sha256": "one-frozen-selection"} if is_train else None
        ),
    }


def _matrix(tmp_path: Path) -> tuple[Path, list[CheckpointSpec]]:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    specs = [
        CheckpointSpec(f"config-{index}", tmp_path / f"checkpoint-{index}.pt", f"sha-{index}", "identity")
        for index in range(6)
    ]
    for spec in specs:
        for surface in SURFACE_GEOMETRY:
            train_dir = runs / f"{spec.name}__{surface}__train256"
            train_dir.mkdir()
            train_path = train_dir / "diagnostics.json"
            train_path.write_text(
                json.dumps(_report(spec, surface, "train", 1.0, None)), encoding="utf-8"
            )
            val_epe = {"native": 3.0, "rect-letterbox": 2.0, "scale-fill": 2.5}[surface]
            val_dir = runs / f"{spec.name}__{surface}__val768"
            val_dir.mkdir()
            (val_dir / "diagnostics.json").write_text(
                json.dumps(_report(spec, surface, "val", val_epe, train_path)), encoding="utf-8"
            )
    return runs, specs


def test_aggregate_matrix_validates_all_cells_and_emits_decision(tmp_path: Path):
    runs, specs = _matrix(tmp_path)

    result = aggregate_matrix(runs, specs, tmp_path)

    assert result["cell_count"] == 36
    assert result["recommended_stage_b_focus"] == "input_resolution_or_preprocessing"
    matrix = json.loads((tmp_path / "matrix.json").read_text(encoding="utf-8"))
    decision = json.loads((tmp_path / "decision.json").read_text(encoding="utf-8"))
    assert matrix["cell_count"] == 36
    assert len(matrix["rows"]) == 36
    assert decision["per_config"]["config-0"]["native_to_rect_epe_ratio"] == pytest.approx(1.5)
    assert decision["per_config"]["config-0"]["surfaces"]["native"]["retain_global_scale_route"]


def test_aggregate_matrix_rejects_missing_or_wrong_count_cell(tmp_path: Path):
    runs, specs = _matrix(tmp_path)
    missing = runs / "config-0__native__val768" / "diagnostics.json"
    missing.unlink()
    with pytest.raises(ValueError, match="matrix identity mismatch"):
        aggregate_matrix(runs, specs, tmp_path / "missing-output")

    runs, specs = _matrix(tmp_path / "second")
    path = runs / "config-0__native__val768" / "diagnostics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["diagnostics"]["raw_primary"]["image_count"] = 767
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="image count mismatch"):
        aggregate_matrix(runs, specs, tmp_path / "bad-count-output")
