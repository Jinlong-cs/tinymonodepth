from __future__ import annotations

import hashlib
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ultralytics.nn.modules.head import Depth
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import DepthLoss26

from tinymonodepth.stage_c import (
    BASELINE,
    OFFICIAL_PT_SHA256,
    SOURCE_COUNTS,
    SOURCE_DATASET_IDENTITY_SHA256,
    SOURCE_DATA_YAML_SHA256,
    SOURCE_IDENTITY_PATHS,
    SOURCE_SCENE_COUNTS,
    SOURCE_TRAIN_LIST_SHA256,
    SOURCE_TRAIN_MEMBERSHIP_SHA256,
    SOURCE_TRUE_HEAD_TOTAL_COUNT,
    SOURCE_VAL_LIST_SHA256,
    SOURCE_VAL_MEMBERSHIP_SHA256,
    SOURCE_VALID_PIXEL_COUNT,
    STAGE_C_BATCH,
    STAGE_C_EPOCH_CHOICES,
    STAGE_C_EPOCHS,
    STAGE_C_HEAD_HW,
    STAGE_C_METRIC_LANES,
    STAGE_C_STE_LANES,
    TWENTY_EPOCH_EPE_MAX_M,
    TWENTY_EPOCH_RMSE_MAX_M,
    UPSTREAM_DEPTH_FORWARD_SHA256,
    UPSTREAM_DEPTH_LOSS_SHA256,
    RunConfig,
    StageCCumulativeDepthLoss,
    StageCTrainer,
    _assert_finite_gradients,
    _assert_finite_training_state,
    _audit_checkpoint_serialization_state,
    _audit_results_csv,
    _bind_stage_c_trainer,
    _environment,
    _direct_20_authorization,
    _direct_20_predecessor_source_commit,
    _load_verified_official_depth_model,
    _recompute_decision_file,
    _verify_clean_checkpoint_load,
    build_parser,
    compare_cumulative_candidate_lanes as _compare_cumulative_candidate_lanes,
    compare_twenty_epoch_lanes as _compare_twenty_epoch_lanes,
    depth_forward_lane,
    evaluate_five_epoch_gate,
    evaluate_twenty_epoch_gate,
    run_stage_c,
    straight_through_clamp,
    source_code_identity,
    training_overrides,
    verify_forward_and_gradient_contract,
    verify_five_epoch_prerequisite,
    verify_diagnostic_five_epoch_prerequisite,
    verify_reference_prerequisite,
    verify_loss_contract,
    verify_predecessor_decision,
    write_cumulative_candidate_comparison,
    write_twenty_epoch_comparison,
)


def _source_audit() -> dict:
    return {
        "splits": {
            "train": {"membership_sha256": "train-membership"},
            "val": {"membership_sha256": "val-membership"},
        }
    }


def _rows(epe: float, rmse: float, *, epochs: int = STAGE_C_EPOCHS) -> list[dict]:
    rows = []
    for epoch in range(epochs):
        rows.append(
            {
                "epoch": epoch,
                "image_count": SOURCE_COUNTS["val"],
                "pixel_count": SOURCE_VALID_PIXEL_COUNT,
                "epe_m": epe if epoch == epochs - 1 else BASELINE["epe_m"],
                "rmse_m": rmse if epoch == epochs - 1 else BASELINE["rmse_m"],
                "scale_ratio": 1.0,
                "coverage": 1.0,
                "pred_gt_8m_fraction": 0.0,
                "invalid_nonfinite_count": 0,
                "invalid_nonpositive_count": 0,
                "true_head_ge_5_count": 100,
                "true_head_finite_count": SOURCE_TRUE_HEAD_TOTAL_COUNT,
                "true_head_total_count": SOURCE_TRUE_HEAD_TOTAL_COUNT,
                "true_head_ge_5_fraction": 100 / SOURCE_TRUE_HEAD_TOTAL_COUNT,
                "per_scene": {
                    scene: {
                        "image_count": count,
                        "epe_m": epe,
                        "rmse_m": rmse,
                        "scale_ratio": 1.0,
                        "pred_gt_8m_fraction": 0.0,
                        "true_head_ge_5_count": (
                            100
                            if scene == next(iter(SOURCE_SCENE_COUNTS["val"]))
                            else 0
                        ),
                        "true_head_finite_count": count * 88 * 160,
                        "true_head_total_count": count * 88 * 160,
                    }
                    for scene, count in SOURCE_SCENE_COUNTS["val"].items()
                },
            }
        )
    return rows


def _trusted_source_identity() -> dict:
    return {
        "commit": "a" * 40,
        "git_head": "a" * 40,
        "commit_verified": True,
        "files": {path: hashlib.sha256(path.encode()).hexdigest() for path in SOURCE_IDENTITY_PATHS},
        "root": "/source",
    }


def _manifest(lane: str, curve: dict, *, epochs: int | None = None) -> dict:
    epochs = int(curve["epochs"] if epochs is None else epochs)
    gate = evaluate_five_epoch_gate(curve["rows"]) if epochs == 5 else evaluate_twenty_epoch_gate(curve["rows"])
    gate_key = "gate5" if epochs == 5 else "gate20_eligibility"
    prerequisite = (
        {
            "path": f"/{lane}/matched5.json",
            "sha256": hashlib.sha256(f"{lane}-matched5".encode()).hexdigest(),
            "candidate_lane": lane,
            "predecessor_lane": {"clamp-ste": "control", "metric-loss": "clamp-ste", "range-penalty": "metric-loss"}[
                lane
            ],
            "source_commit": "a" * 40,
            "passed": True,
            "advance_to_20_epochs": True,
        }
        if epochs == 20 and lane != "control"
        else None
    )
    source_audit = {
        "schema_version": 1,
        "data_yaml": "/data/dataset-front.yaml",
        "data_yaml_sha256": SOURCE_DATA_YAML_SHA256,
        "dataset_identity_sha256": SOURCE_DATASET_IDENTITY_SHA256,
        "test_split_opened": False,
        "train_val_overlap": 0,
        "splits": {
            "train": {
                "count": SOURCE_COUNTS["train"],
                "list": "/data/views/front/train.txt",
                "list_sha256": SOURCE_TRAIN_LIST_SHA256,
                "membership_sha256": SOURCE_TRAIN_MEMBERSHIP_SHA256,
                "scene_counts": SOURCE_SCENE_COUNTS["train"],
            },
            "val": {
                "count": SOURCE_COUNTS["val"],
                "list": "/data/views/front/val.txt",
                "list_sha256": SOURCE_VAL_LIST_SHA256,
                "membership_sha256": SOURCE_VAL_MEMBERSHIP_SHA256,
                "scene_counts": SOURCE_SCENE_COUNTS["val"],
            },
        },
    }
    overrides = training_overrides(
        RunConfig(
            model=Path("/models/yolo26n-depth.pt"),
            data=Path(source_audit["data_yaml"]),
            output_dir=Path(f"/{lane}"),
            device="0",
            lane=lane,
            source_commit="a" * 40,
            epochs=epochs,
        ),
        source_audit,
    )
    checkpoint_args = {key: value for key, value in overrides.items() if not key.startswith("_")}
    epoch_records = []
    checkpoints = []
    for epoch in range(epochs):
        updates = (epoch + 1) * 363
        checkpoint_path = f"/{lane}/train/weights/epoch{epoch}.pt"
        checkpoint_sha = _checkpoint_sha(lane, epoch)
        epoch_records.append(
            {
                "epoch_zero_based": epoch,
                "optimizer_updates": updates,
                "ema_updates": updates,
                "serialization_audit": {
                    "fp16_max": 65504.0,
                    "model": {
                        "floating_tensor_count": 1,
                        "element_count": 1,
                        "max_abs": 1.0,
                        "finite": True,
                        "fp16_representable": True,
                    },
                    "ema": {
                        "floating_tensor_count": 1,
                        "element_count": 1,
                        "max_abs": 1.0,
                        "finite": True,
                        "fp16_representable": True,
                    },
                    "optimizer": {
                        "floating_tensor_count": 1,
                        "fp16_converted_tensor_count": 1,
                        "element_count": 1,
                        "max_abs": 1.0,
                        "finite": True,
                        "fp16_representable": True,
                    },
                    "upstream_repair_required": False,
                },
                "path": checkpoint_path,
                "sha256": checkpoint_sha,
            }
        )
        checkpoints.append(
            {
                "epoch": epoch,
                "expected_epoch_zero_based": epoch,
                "updates": updates,
                "path": checkpoint_path,
                "sha256": checkpoint_sha,
                "size_bytes": 1,
                "task": "depth",
                "cal_a": 1.0,
                "cal_b": 0.0,
                "criterion_none": True,
                "dynamic_forward_none": True,
                "ultralytics_version": "8.4.130",
                "train_args": checkpoint_args,
            }
        )
    return {
        "status": "completed",
        "lane": lane,
        "phase": "five-epoch-early-gate" if epochs == 5 else "twenty-epoch-extension",
        "reference_only": False,
        "diagnostic_only": False,
        "five_epoch_prerequisite": prerequisite,
        "reference_prerequisite": None,
        gate_key: gate,
        "source_code": _trusted_source_identity(),
        "source_checkpoint": {
            "path": "/models/yolo26n-depth.pt",
            "sha256": OFFICIAL_PT_SHA256,
        },
        "environment": {
            "python": "3.12.3 (test build)",
            "executable": "/repo/.venv/bin/python",
            "platform": "Linux-test",
            "torch": "2.13.0+cu130",
            "torch_cuda": "13.0",
            "cuda_available": True,
            "ultralytics": "8.4.130",
            "cuda_devices": ["NVIDIA GeForce RTX 5090 D v2"],
        },
        "source_audit": source_audit,
        "loss_contract": verify_loss_contract(lane),
        "training_contract": {
            "lane": lane,
            "native_hw": [352, 640],
            "train_rows": SOURCE_COUNTS["train"],
            "val_rows": SOURCE_COUNTS["val"],
            "test_split_opened": False,
            "epochs": epochs,
            "batch": 8,
            "nbs": 8,
            "accumulate": 1,
            "updates_per_epoch": 363,
            "optimizer_updates": 363 * epochs,
            "automatic_calibration": False,
            "oom_auto_batch": False,
            "nan_recovery": False,
        },
        "effective_overrides": overrides,
        "calibration_reset": {
            "reason": "training loss supervises uncalibrated depth; epoch checkpoints must not retain source eval scale",
            "source": {"cal_a": 1.0, "cal_b": -0.19384765625},
            "training": {"cal_a": 1.0, "cal_b": 0.0},
        },
        "step0": {
            "sha256": hashlib.sha256(f"step0-{lane}".encode()).hexdigest(),
            "path": f"/{lane}/step0.pt",
            "size_bytes": 1,
            "epoch": -1,
            "updates": 0,
            "task": "depth",
            "cal_a": 1.0,
            "cal_b": 0.0,
            "optimizer_present": False,
            "ema_present": False,
            "ultralytics_version": "8.4.56",
            "train_args": {
                "model": "/models/yolo26n-depth.pt",
                "data": "/upstream/depth-mega.yaml",
                "imgsz": 768,
                "single_cls": False,
                "task": "depth",
            },
        },
        "lane_contract": {
            "lane": lane,
            "patched": lane in STAGE_C_STE_LANES,
            "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
            "forward_semantics": "hard clamp [-4,5] then exp",
            "backward_semantics": (
                "identity through clamp" if lane in STAGE_C_STE_LANES else "official hard-clamp gradient"
            ),
            "training_outputs": ["depth", "raw_log_depth"] if lane in STAGE_C_STE_LANES else ["depth"],
        },
        "forward_gradient_contract": {
            "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
            "comparisons": {
                mode: {"torch_equal": True, "max_abs_diff": 0.0, "shape": [1, 1, 88, 160]}
                for mode in ("train", "eval")
            },
            "gradient_probe_inputs": [-5.0, 0.0, 6.0],
            "official_gradient": [0.0, 1.0, 0.0],
            "straight_through_gradient": [1.0, 1.0, 1.0],
            "ste_training_outputs": ["depth", "raw_log_depth"],
            "ste_raw_redecode_equal": True,
        },
        "trainer": {
            "epoch_zero_based": epochs - 1,
            "pipeline_build_count": 1,
            "optimizer_updates": 363 * epochs,
            "ema_updates": 363 * epochs,
            "epoch_records": epoch_records,
            "criterion_audit": {
                "class": "StageCCumulativeDepthLoss" if lane in STAGE_C_METRIC_LANES else "DepthLoss26",
                "loss_names": verify_loss_contract(lane)["definition"]["loss_names"],
                "stage_c_lane": lane if lane in STAGE_C_METRIC_LANES else None,
                "verified": True,
            },
            "loader_audit": {
                split: {
                    "count": SOURCE_COUNTS[split],
                    "batch": 8,
                    "batches": (SOURCE_COUNTS[split] + 7) // 8,
                    "drop_last": False,
                    "augment": False,
                    "rect": False,
                    "membership_sha256": (
                        SOURCE_TRAIN_MEMBERSHIP_SHA256
                        if split == "train"
                        else SOURCE_VAL_MEMBERSHIP_SHA256
                    ),
                    "label_cache": f"/{lane}/cache/{split}.cache",
                    "label_cache_sha256": hashlib.sha256(f"{lane}-{split}-cache".encode()).hexdigest(),
                }
                for split in ("train", "val")
            },
        },
        "checkpoints": checkpoints,
        "loss_history": {
            "path": f"/{lane}/train/results.csv",
            "sha256": hashlib.sha256(f"{lane}-{epochs}-results".encode()).hexdigest(),
            "row_count": epochs,
            "columns": [
                "epoch",
                "time",
                *[f"train/{name}" for name in verify_loss_contract(lane)["definition"]["loss_names"]],
                "lr/pg0",
            ],
            "required_loss_columns": [
                f"train/{name}" for name in verify_loss_contract(lane)["definition"]["loss_names"]
            ],
            "loss_summaries": {
                f"train/{name}": {"first": 1.0, "last": 0.5, "min": 0.5, "max": 1.0}
                for name in verify_loss_contract(lane)["definition"]["loss_names"]
            },
        },
        "checkpoint_portability": {
            "loaded": True,
            "criterion_none": True,
            "dynamic_forward_none": True,
            "head_count": 1,
            "repository_importable": False,
            "site_pth_processed": False,
            "path": f"/{lane}/train/weights/epoch{epochs - 1}.pt",
            "sha256": _checkpoint_sha(lane, epochs - 1),
        },
        "artifacts": {
            "raw_metric_curve_json_sha256": hashlib.sha256(
                (json.dumps(curve, indent=2, sort_keys=True) + "\n").encode()
            ).hexdigest(),
            "results_csv_sha256": hashlib.sha256(f"{lane}-{epochs}-results".encode()).hexdigest(),
            f"{gate_key}_json_sha256": hashlib.sha256(
                (json.dumps(gate, indent=2, sort_keys=True) + "\n").encode()
            ).hexdigest(),
        },
    }


def _curve(lane: str, rows: list[dict]) -> dict:
    epochs = len(rows)
    return {
        "schema_version": 1,
        "protocol": "Stage A raw/native/identity",
        "lane": lane,
        "epochs": epochs,
        "rows": [
            {
                **row,
                "optimizer_updates": (int(row["epoch"]) + 1) * 363,
                "checkpoint": f"/{lane}/train/weights/epoch{int(row['epoch'])}.pt",
                "checkpoint_sha256": _checkpoint_sha(lane, int(row["epoch"])),
            }
            for row in rows
        ],
    }


def _checkpoint_sha(lane: str, epoch: int) -> str:
    return hashlib.sha256(f"{lane}-epoch-{epoch}".encode()).hexdigest()


def _write_fixture_json(path: Path, payload: dict) -> Path:
    """Persist one fixture payload with the same canonical bytes used by writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _lineage_curve(
    lane: str,
    *,
    epochs: int,
    epe: float,
    rmse: float,
    saturation_count: int,
) -> dict:
    """Build a validator-consistent curve with an explicit final saturation count."""
    curve = _curve(lane, _rows(epe, rmse, epochs=epochs))
    final = curve["rows"][-1]
    final["true_head_ge_5_count"] = saturation_count
    final["true_head_ge_5_fraction"] = saturation_count / SOURCE_TRUE_HEAD_TOTAL_COUNT
    first_scene = next(iter(SOURCE_SCENE_COUNTS["val"]))
    final["per_scene"][first_scene]["true_head_ge_5_count"] = saturation_count
    return curve


def _materialize_lineage_run(
    root: Path,
    lane: str,
    *,
    epochs: int,
    epe: float,
    rmse: float,
    saturation_count: int,
    predecessor_decision: dict | None = None,
    five_epoch_prerequisite: dict | None = None,
    reference_only: bool = False,
    reference_prerequisite: dict | None = None,
) -> tuple[Path, Path, dict, dict]:
    """Materialize a manifest/curve pair after all lineage fields are known."""
    curve = _lineage_curve(
        lane,
        epochs=epochs,
        epe=epe,
        rmse=rmse,
        saturation_count=saturation_count,
    )
    manifest = _manifest(lane, curve, epochs=epochs)
    if predecessor_decision is not None:
        manifest["predecessor_decision"] = deepcopy(predecessor_decision)
        manifest["diagnostic_only"] = bool(predecessor_decision.get("diagnostic_only", False))
    if five_epoch_prerequisite is not None:
        manifest["five_epoch_prerequisite"] = deepcopy(five_epoch_prerequisite)
    if reference_only:
        manifest["reference_only"] = True
        manifest["reference_prerequisite"] = deepcopy(reference_prerequisite)
        manifest["five_epoch_prerequisite"] = None
    manifest_path = _write_fixture_json(root / f"{lane}-{epochs}-manifest.json", manifest)
    curve_path = _write_fixture_json(root / f"{lane}-{epochs}-curve.json", curve)
    return manifest_path, curve_path, manifest, curve


def _build_c1_20_failed_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Create writer-produced C1-20 failure and its real C1-5 promotion proof."""
    monkeypatch.setattr(
        "tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity()
    )
    root = tmp_path / "c1"
    control5 = _materialize_lineage_run(
        root, "control", epochs=5, epe=1.2, rmse=1.5, saturation_count=100
    )
    clamp5 = _materialize_lineage_run(
        root, "clamp-ste", epochs=5, epe=1.0, rmse=1.0, saturation_count=50
    )
    c1_5_path = root / "c1-5-decision.json"
    c1_5_report = write_cumulative_candidate_comparison(
        control5[0],
        control5[1],
        clamp5[0],
        clamp5[1],
        c1_5_path,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert c1_5_report["passed"] is True
    c1_5_summary = verify_five_epoch_prerequisite(
        c1_5_path,
        candidate_lane="clamp-ste",
        trusted_source_identity=_trusted_source_identity(),
    )

    control20 = _materialize_lineage_run(
        root, "control", epochs=20, epe=1.2, rmse=2.0, saturation_count=100
    )
    clamp20 = _materialize_lineage_run(
        root,
        "clamp-ste",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=100,
        five_epoch_prerequisite=c1_5_summary,
    )
    c1_20_path = root / "c1-20-decision.json"
    c1_20_report = write_twenty_epoch_comparison(
        control20[0],
        control20[1],
        clamp20[0],
        clamp20[1],
        c1_20_path,
        five_epoch_decision_path=c1_5_path,
    )
    assert c1_20_report["passed"] is False
    assert c1_20_report["candidate_lane"] == "clamp-ste"
    assert c1_20_report["next_lane"] == "metric-loss"
    return {
        "root": root,
        "control5": control5,
        "clamp5": clamp5,
        "c1_5": c1_5_path,
        "c1_5_summary": c1_5_summary,
        "control20": control20,
        "clamp20": clamp20,
        "c1_20": c1_20_path,
        "c1_20_report": c1_20_report,
    }


def _build_c1_reference_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Create a file-backed failed-but-eligible C1-5 reference authorization."""
    monkeypatch.setattr(
        "tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity()
    )
    root = tmp_path / "reference-c1"
    # Both lanes are absolutely eligible against the frozen baseline, but the
    # candidate does not strictly improve the matched control.  This is the
    # precise Option-B state that authorizes a reference-only C1-20 run.
    control5 = _materialize_lineage_run(
        root, "control", epochs=5, epe=1.0, rmse=1.0, saturation_count=50
    )
    clamp5 = _materialize_lineage_run(
        root, "clamp-ste", epochs=5, epe=1.0, rmse=1.0, saturation_count=50
    )
    decision = root / "c1-5-reference-decision.json"
    report = write_cumulative_candidate_comparison(
        control5[0],
        control5[1],
        clamp5[0],
        clamp5[1],
        decision,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert report["passed"] is False
    assert report["candidate_absolute_eligibility"] is True
    assert report["reference_extension_authorized"] is True
    assert report["selected_candidate"] is None
    assert report["next_lane"] == "clamp-ste"
    assert report["next_epochs"] == 20
    assert report["transition_kind"] == "reference-extension"
    summary = verify_reference_prerequisite(
        decision,
        trusted_source_identity=_trusted_source_identity(),
    )
    return {
        "root": root,
        "control5": control5,
        "clamp5": clamp5,
        "decision": decision,
        "report": report,
        "summary": summary,
    }


def _build_c2_5_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    c1: dict,
    *,
    passing: bool,
) -> tuple[Path, dict, tuple[Path, Path, dict, dict]]:
    """Build a C2-5 decision, binding the C1-20 authorization decision."""
    root = tmp_path / ("c2-5-pass" if passing else "c2-5-fail")
    c1_summary = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    metric5 = _materialize_lineage_run(
        root,
        "metric-loss",
        epochs=5,
        epe=0.9 if passing else 1.1,
        rmse=0.9 if passing else 1.0,
        saturation_count=10 if passing else 50,
        predecessor_decision=c1_summary,
    )
    decision = root / "c2-5-decision.json"
    report = write_cumulative_candidate_comparison(
        c1["clamp5"][0],
        c1["clamp5"][1],
        metric5[0],
        metric5[1],
        decision,
        candidate_lane="metric-loss",
        epochs=5,
        predecessor_decision_path=c1["c1_20"],
    )
    assert report["passed"] is passing
    if passing:
        assert report["advance_to_20_epochs"] is True
    else:
        assert report["next_lane"] == "range-penalty"
    return decision, report, metric5


def _valid_clamp20_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    curve: dict,
    *,
    c1: dict | None = None,
) -> dict:
    """Attach a real passed C1-5 promotion proof to an in-memory C1-20 manifest."""
    c1 = c1 or _build_c1_20_failed_lineage(tmp_path / "auth-seed", monkeypatch)
    manifest = _manifest("clamp-ste", curve, epochs=20)
    manifest["five_epoch_prerequisite"] = deepcopy(c1["c1_5_summary"])
    return manifest


def compare_twenty_epoch_lanes(
    control_manifest: dict,
    control_curve: dict,
    candidate_manifest: dict,
    candidate_curve: dict,
) -> dict:
    return _compare_twenty_epoch_lanes(
        control_manifest,
        control_curve,
        candidate_manifest,
        candidate_curve,
        trusted_source_identity=_trusted_source_identity(),
    )


def compare_cumulative_candidate_lanes(
    predecessor_manifest: dict,
    predecessor_curve: dict,
    candidate_manifest: dict,
    candidate_curve: dict,
    *,
    candidate_lane: str,
    epochs: int,
    control_manifest: dict | None = None,
    control_curve: dict | None = None,
) -> dict:
    return _compare_cumulative_candidate_lanes(
        predecessor_manifest,
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane=candidate_lane,
        epochs=epochs,
        trusted_source_identity=_trusted_source_identity(),
        control_manifest=control_manifest,
        control_curve=control_curve,
    )


class _LossModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.args = SimpleNamespace(dlog=1.0, dgrad=0.5, dlam=0.0)


def test_straight_through_clamp_preserves_values_and_replaces_gradient():
    official = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    official_output = official.clamp(-4.0, 5.0)
    official_output.sum().backward()
    candidate = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    candidate_output = straight_through_clamp(candidate)
    candidate_output.sum().backward()
    assert torch.equal(candidate_output, official_output)
    assert official.grad.tolist() == [0.0, 1.0, 0.0]
    assert candidate.grad.tolist() == [1.0, 1.0, 1.0]


def test_clamp_lane_keeps_forward_and_loss_exact_but_changes_saturated_head_gradient():
    torch.manual_seed(17)
    official_head = Depth(c_mid=16, ch=(4, 8, 16)).train()
    with torch.no_grad():
        official_head.head[-1].weight.zero_()
        official_head.head[-1].bias.fill_(6.0)
    candidate_head = deepcopy(official_head)
    features = [
        torch.randn(1, 4, 8, 16),
        torch.randn(1, 8, 4, 8),
        torch.randn(1, 16, 2, 4),
    ]
    official_output = official_head([value.clone() for value in features])
    with depth_forward_lane("clamp-ste"):
        candidate_output = candidate_head([value.clone() for value in features])
    target = {"depth": torch.ones((1, 8, 16))}
    official_loss, _ = DepthLoss26(_LossModel())(official_output, target)
    candidate_loss, _ = DepthLoss26(_LossModel())(candidate_output, target)
    assert torch.equal(official_output["depth"], candidate_output["depth"])
    assert torch.equal(official_loss, candidate_loss)
    official_loss.sum().backward()
    candidate_loss.sum().backward()
    assert torch.equal(
        official_head.head[-1].bias.grad,
        torch.zeros_like(official_head.head[-1].bias.grad),
    )
    assert torch.count_nonzero(candidate_head.head[-1].bias.grad).item() == 1


def test_loss_definition_and_vendor_hash_are_frozen():
    contract = verify_loss_contract("metric-loss")
    assert contract["definition"]["metric_smooth_l1"]["beta_m"] == 1.0
    assert contract["definition"]["metric_smooth_l1"]["weight"] == 1.0
    assert contract["definition"]["range_penalty"]["enabled"] is False
    assert contract["probes"]["valid_mask"] == [False, False, True, True]
    assert contract["probes"]["saturated_metric_gradient_nonzero"] is True


def test_stage_c_metric_criterion_matches_resize_mask_and_exact_batch_scaling():
    batch_size = 2
    model = _LossModel()
    criterion = StageCCumulativeDepthLoss(model, "metric-loss")
    pred = torch.linspace(0.5, 12.0, batch_size * STAGE_C_HEAD_HW[0] * STAGE_C_HEAD_HW[1]).reshape(
        batch_size, 1, *STAGE_C_HEAD_HW
    )
    pred.requires_grad_()
    gt = torch.linspace(0.4, 7.5, batch_size * 352 * 640).reshape(batch_size, 352, 640)
    gt[0, 0, 0] = 0.0
    gt[0, 0, 1] = 0.001
    gt[0, 0, 2] = 0.0011
    gt[0, 0, 3] = 9.0  # The frozen metric-loss mask has no extra GT <= 8 m condition.
    batch = {"depth": gt}

    upstream_loss, _ = DepthLoss26(model)({"depth": pred}, batch)
    loss, items = criterion({"depth": pred}, batch)
    resized_true = F.interpolate(pred, size=(352, 640), mode="bilinear", align_corners=True)
    resized_false = F.interpolate(pred, size=(352, 640), mode="bilinear", align_corners=False)
    valid = gt.unsqueeze(1) > 0.001
    expected_metric = F.smooth_l1_loss(
        resized_true[valid], gt.unsqueeze(1)[valid], beta=1.0, reduction="mean"
    )
    wrong_resize_metric = F.smooth_l1_loss(
        resized_false[valid], gt.unsqueeze(1)[valid], beta=1.0, reduction="mean"
    )

    assert loss.shape == (3,)
    assert set(items) == {"dlog_loss", "dgrad_loss", "dmetric_loss"}
    assert torch.equal(loss[:2], upstream_loss)
    assert items["dmetric_loss"].item() == pytest.approx(expected_metric.item())
    assert loss[2].item() == pytest.approx(expected_metric.item() * batch_size)
    assert expected_metric.item() != pytest.approx(wrong_resize_metric.item())
    loss.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_stage_c_metric_criterion_uses_every_nonempty_valid_set_even_below_ten_pixels():
    criterion = StageCCumulativeDepthLoss(_LossModel(), "metric-loss")
    pred = torch.ones((2, 1, *STAGE_C_HEAD_HW), requires_grad=True)
    gt = torch.zeros((2, 352, 640))
    gt.reshape(-1)[:9] = 1.5
    loss, items = criterion({"depth": pred}, {"depth": gt})
    expected_metric = F.smooth_l1_loss(
        torch.ones(9), torch.full((9,), 1.5), beta=1.0, reduction="mean"
    )
    assert loss.shape == (3,)
    assert torch.equal(loss[:2], torch.zeros_like(loss[:2]))
    assert items["dmetric_loss"].item() == pytest.approx(expected_metric.item())
    assert loss[2].item() == pytest.approx(expected_metric.item() * 2)
    loss.sum().backward()
    assert pred.grad is not None and torch.count_nonzero(pred.grad).item() > 0


def test_stage_c_metric_criterion_keeps_attached_zero_only_for_empty_valid_set():
    criterion = StageCCumulativeDepthLoss(_LossModel(), "metric-loss")
    pred = torch.ones((2, 1, *STAGE_C_HEAD_HW), requires_grad=True)
    loss, items = criterion({"depth": pred}, {"depth": torch.zeros((2, 352, 640))})
    assert torch.equal(loss, torch.zeros_like(loss))
    assert items["dmetric_loss"].item() == 0.0
    loss.sum().backward()
    assert pred.grad is not None and torch.equal(pred.grad, torch.zeros_like(pred.grad))


def test_metric_lane_does_not_consume_auxiliary_raw_logits():
    criterion = StageCCumulativeDepthLoss(_LossModel(), "metric-loss")
    pred = torch.ones((1, 1, *STAGE_C_HEAD_HW), requires_grad=True)
    gt = torch.full((1, 352, 640), 2.0)
    without_raw = criterion({"depth": pred}, {"depth": gt})
    with_raw = criterion(
        {"depth": pred, "raw_log_depth": torch.full_like(pred, 1_000.0)},
        {"depth": gt},
    )
    assert torch.equal(without_raw[0], with_raw[0])
    assert all(torch.equal(without_raw[1][key], with_raw[1][key]) for key in without_raw[1])


def test_stage_c_range_criterion_uses_full_native_head_and_exact_batch_scaling():
    batch_size = 2
    criterion = StageCCumulativeDepthLoss(_LossModel(), "range-penalty")
    pred = torch.ones((batch_size, 1, *STAGE_C_HEAD_HW), requires_grad=True)
    gt = torch.ones((batch_size, 352, 640))
    with pytest.raises(ValueError, match="raw_log_depth"):
        criterion({"depth": pred}, {"depth": gt})

    raw = torch.full((batch_size, 1, *STAGE_C_HEAD_HW), 1.0)
    raw[0, 0, 0, 0] = 3.0
    raw[1, 0, 0, 1] = -100.0  # No lower-range penalty.
    raw.requires_grad_()
    loss, items = criterion({"depth": pred, "raw_log_depth": raw}, {"depth": gt})
    expected_range = torch.relu(raw.detach() - 2.0794415416798357).mean()
    assert loss.shape == (4,)
    assert "dmetric_loss" in items and "drange_loss" in items
    assert items["drange_loss"].item() == pytest.approx(expected_range.item())
    assert loss[3].item() == pytest.approx(expected_range.item() * batch_size)
    loss.sum().backward()
    assert raw.grad[0, 0, 0, 0].item() > 0
    assert raw.grad[1, 0, 0, 1].item() == 0.0


@pytest.mark.parametrize(
    "bad_shape",
    [(2, 1, 87, 160), (2, 1, 88, 159), (2, 2, 88, 160), (1, 1, 88, 160)],
)
def test_stage_c_range_criterion_rejects_raw_head_shape_drift(bad_shape: tuple[int, ...]):
    criterion = StageCCumulativeDepthLoss(_LossModel(), "range-penalty")
    pred = torch.ones((2, 1, *STAGE_C_HEAD_HW), requires_grad=True)
    raw = torch.ones(bad_shape, requires_grad=True)
    with pytest.raises(ValueError, match="raw head shape drift"):
        criterion({"depth": pred, "raw_log_depth": raw}, {"depth": torch.ones((2, 352, 640))})


def test_stage_c_range_validation_fallback_is_zero_only_without_gradients():
    criterion = StageCCumulativeDepthLoss(_LossModel(), "range-penalty")
    pred = torch.ones((2, 1, *STAGE_C_HEAD_HW))
    with torch.inference_mode():
        loss, items = criterion(pred, {"depth": torch.ones((2, 352, 640))})
    assert loss[3].item() == 0.0
    assert items["drange_loss"].item() == 0.0


def test_metric_loss_training_outputs_are_explicit_and_eval_is_unchanged():
    torch.manual_seed(3)
    head = Depth(c_mid=16, ch=(4, 8, 16)).train()
    inputs = [torch.randn(1, 4, 8, 16), torch.randn(1, 8, 4, 8), torch.randn(1, 16, 2, 4)]
    with depth_forward_lane("metric-loss"):
        train_output = head([value.clone() for value in inputs])
    assert set(train_output) == {"depth", "raw_log_depth"}
    head.eval()
    with depth_forward_lane("metric-loss"):
        eval_output = head([value.clone() for value in inputs])
    assert isinstance(eval_output, torch.Tensor)


@pytest.mark.parametrize("lane", ["metric-loss", "range-penalty"])
def test_stage_c_trainer_installs_exact_cumulative_criterion(lane: str):
    trainer = object.__new__(StageCTrainer)
    trainer.model = _LossModel()
    trainer.data = {"nc": 0, "names": {}}
    trainer.args = trainer.model.args
    trainer.stage_c_lane = lane
    StageCTrainer.set_model_attributes(trainer)
    assert isinstance(trainer.model.criterion, StageCCumulativeDepthLoss)
    assert trainer.model.criterion.stage_c_lane == lane
    assert tuple(trainer.model.criterion.loss_names) == tuple(
        verify_loss_contract(lane)["definition"]["loss_names"]
    )


def _populated_optimizer_state() -> tuple[torch.nn.Module, torch.nn.Module, torch.optim.Optimizer]:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model(torch.ones((1, 2))).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    return model, deepcopy(model), optimizer


def test_checkpoint_serialization_audit_proves_upstream_repair_paths_are_noops():
    model, ema, optimizer = _populated_optimizer_state()
    report = _audit_checkpoint_serialization_state(model, ema, optimizer)
    assert report["upstream_repair_required"] is False
    assert report["model"]["finite"] is True
    assert report["ema"]["fp16_representable"] is True
    assert report["optimizer"]["fp16_converted_tensor_count"] > 0


def test_checkpoint_serialization_audit_rejects_nonfinite_and_fp16_overflow_before_upstream_save():
    model, ema, optimizer = _populated_optimizer_state()
    with torch.no_grad():
        next(ema.parameters()).fill_(float("inf"))
    with pytest.raises(RuntimeError, match="EMA tensor is non-finite"):
        _audit_checkpoint_serialization_state(model, ema, optimizer)

    ema = deepcopy(model)
    with torch.no_grad():
        next(model.parameters()).fill_(65505.0)
    with pytest.raises(RuntimeError, match="model tensor exceeds FP16 checkpoint range"):
        _audit_checkpoint_serialization_state(model, ema, optimizer)


def test_optimizer_step_guards_reject_nonfinite_gradients_and_state():
    model, ema, optimizer = _populated_optimizer_state()
    next(model.parameters()).grad = torch.full_like(next(model.parameters()), float("inf"))
    with pytest.raises(RuntimeError, match="gradient is non-finite"):
        _assert_finite_gradients(model)

    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    _assert_finite_gradients(model)
    with torch.no_grad():
        next(ema.parameters()).fill_(float("nan"))
    with pytest.raises(RuntimeError, match="EMA tensor is non-finite"):
        _assert_finite_training_state(model, ema, optimizer)


def test_cumulative_clamp_five_epoch_comparator_passes_matched_predecessor_gate():
    control_curve = _curve("control", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 1.1, epochs=5))
    control_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 99
    report = compare_cumulative_candidate_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert report["passed"] is True
    assert report["advance_to_20_epochs"] is True
    assert report["next_lane"] == "clamp-ste"
    assert all(report["checks"].values())


def test_cumulative_clamp_gate_allows_ineligible_reference_but_requires_candidate():
    control_curve = _curve("control", _rows(2.0, 2.0, epochs=5))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 1.0, epochs=5))
    control_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 10
    report = compare_cumulative_candidate_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert report["reference_eligibility"]["predecessor"] is False
    assert report["checks"]["candidate_eligibility_passed"] is True
    assert report["passed"] is True


@pytest.mark.parametrize("reference_count,candidate_count,expected", [(0, 0, True), (0, 1, False), (100, 100, False)])
def test_cumulative_clamp_five_epoch_saturation_boundary(
    reference_count: int, candidate_count: int, expected: bool
):
    control_curve = _curve("control", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 1.0, epochs=5))
    control_curve["rows"][-1]["true_head_ge_5_count"] = reference_count
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = candidate_count
    report = compare_cumulative_candidate_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert report["checks"]["predecessor_saturation_rule_passed"] is expected
    assert report["passed"] is expected


def test_cumulative_metric_five_epoch_comparator_requires_predecessor_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    predecessor_curve = _curve("clamp-ste", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("metric-loss", _rows(0.9, 1.0, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 50
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    report = compare_cumulative_candidate_lanes(
        _manifest("clamp-ste", predecessor_curve, epochs=5),
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="metric-loss",
        epochs=5,
    )
    assert report["passed"] is True
    assert report["advance_to_20_epochs"] is True
    assert report["next_lane"] == "metric-loss"
    assert report["checks"]["scene_epe_incremental_rule_passed"] is True


def test_cumulative_metric_absolute_ineligibility_blocks_range_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    predecessor_curve = _curve("clamp-ste", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("metric-loss", _rows(0.9, 1.0, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 50
    candidate_curve["rows"][-1]["coverage"] = 0.99
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    report = compare_cumulative_candidate_lanes(
        _manifest("clamp-ste", predecessor_curve),
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="metric-loss",
        epochs=5,
    )
    assert report["passed"] is False
    assert report["checks"]["candidate_eligibility_passed"] is False
    # An absolute C2 eligibility failure still routes to the next diagnostic
    # lane; it is not a terminal stop.  The predecessor decision binding is
    # checked separately by the revision-6 lineage tests below.
    assert report["next_lane"] == "range-penalty"
    assert report["stop_reason"] is None


def test_cumulative_metric_incremental_failure_advances_only_to_range_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    predecessor_curve = _curve("clamp-ste", _rows(0.9, 1.0, epochs=5))
    candidate_curve = _curve("metric-loss", _rows(0.91, 1.0, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 50
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    report = compare_cumulative_candidate_lanes(
        _manifest("clamp-ste", predecessor_curve),
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="metric-loss",
        epochs=5,
    )
    assert report["checks"]["candidate_eligibility_passed"] is True
    assert report["checks"]["aggregate_epe_incremental_rule_passed"] is False
    assert report["passed"] is False
    assert report["next_lane"] == "range-penalty"


def test_cumulative_comparator_rejects_embedded_gate_and_artifact_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    predecessor_curve = _curve("clamp-ste", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("metric-loss", _rows(0.9, 1.0, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 50
    predecessor_manifest = _manifest("clamp-ste", predecessor_curve)
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    candidate_manifest["gate5"]["passed"] = False
    with pytest.raises(ValueError, match="embedded gate5 drift"):
        compare_cumulative_candidate_lanes(
            predecessor_manifest,
            predecessor_curve,
            candidate_manifest,
            candidate_curve,
            candidate_lane="metric-loss",
            epochs=5,
        )

    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    candidate_manifest["artifacts"]["gate5_json_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="gate5 artifact binding drift"):
        compare_cumulative_candidate_lanes(
            predecessor_manifest,
            predecessor_curve,
            candidate_manifest,
            candidate_curve,
            candidate_lane="metric-loss",
            epochs=5,
        )


def test_cumulative_range_five_epoch_comparator_allows_nonworse_epe_but_requires_saturation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_decision, _, c2_metric5 = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=False)
    predecessor_curve = _curve("metric-loss", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("range-penalty", _rows(1.0, 1.05, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 99
    candidate_manifest = _manifest("range-penalty", candidate_curve, epochs=5)
    candidate_manifest["predecessor_decision"] = verify_predecessor_decision(
        c2_decision,
        current_lane="range-penalty",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    candidate_manifest["diagnostic_only"] = True
    predecessor_manifest = _manifest("metric-loss", predecessor_curve, epochs=5)
    predecessor_manifest["predecessor_decision"] = c2_metric5[2]["predecessor_decision"]
    report = compare_cumulative_candidate_lanes(
        # Keep this test's numerical predecessor independent of the C2 fixture;
        # only the authorization decision is carried from the real failed C2-5.
        predecessor_manifest,
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="range-penalty",
        epochs=5,
    )
    assert report["passed"] is True
    assert report["diagnostic_only"] is True
    assert report["next_lane"] is None


def test_cumulative_twenty_epoch_comparator_applies_original_control_promotion_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_5_decision, _, _ = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=True)
    c1_summary = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=20,
        trusted_source_identity=_trusted_source_identity(),
    )
    c2_5_summary = verify_five_epoch_prerequisite(
        c2_5_decision,
        candidate_lane="metric-loss",
        trusted_source_identity=_trusted_source_identity(),
    )
    control_curve = _curve("control", _rows(1.0, 1.0, epochs=20))
    predecessor_curve = _curve("clamp-ste", _rows(0.95, 1.0, epochs=20))
    candidate_curve = _curve("metric-loss", _rows(0.9, 1.0, epochs=20))
    control_curve["rows"][-1]["true_head_ge_5_count"] = 100
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 80
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 5
    control_manifest = _manifest("control", control_curve)
    predecessor_manifest = _manifest("clamp-ste", predecessor_curve, epochs=20)
    predecessor_manifest["five_epoch_prerequisite"] = c1["c1_5_summary"]
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=20)
    candidate_manifest["predecessor_decision"] = c1_summary
    candidate_manifest["five_epoch_prerequisite"] = c2_5_summary
    report = compare_cumulative_candidate_lanes(
        predecessor_manifest,
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="metric-loss",
        epochs=20,
        control_manifest=control_manifest,
        control_curve=control_curve,
    )
    assert report["passed"] is True
    # Revision-8 Option B keeps a numerically passing C2-20 as the matched
    # comparator for C3-20; it is intentionally not selected on its own.
    assert report["selected_candidate"] is None
    assert report["next_lane"] == "range-penalty"
    assert report["transition_kind"] == "matched-comparator"
    assert report["matched_comparator_only"] is True
    assert report["control_promotion"]["saturation"]["passed"] is True


def test_cumulative_metric_twenty_epoch_requires_saturation_improvement_over_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_5_decision, _, _ = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=True)
    c1_summary = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=20,
        trusted_source_identity=_trusted_source_identity(),
    )
    c2_5_summary = verify_five_epoch_prerequisite(
        c2_5_decision,
        candidate_lane="metric-loss",
        trusted_source_identity=_trusted_source_identity(),
    )
    control_curve = _curve("control", _rows(1.0, 1.0, epochs=20))
    predecessor_curve = _curve("clamp-ste", _rows(0.95, 1.0, epochs=20))
    candidate_curve = _curve("metric-loss", _rows(0.9, 1.0, epochs=20))
    control_curve["rows"][-1]["true_head_ge_5_count"] = 100
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 4
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 5
    predecessor_manifest = _manifest("clamp-ste", predecessor_curve, epochs=20)
    predecessor_manifest["five_epoch_prerequisite"] = c1["c1_5_summary"]
    candidate_manifest = _manifest("metric-loss", candidate_curve, epochs=20)
    candidate_manifest["predecessor_decision"] = c1_summary
    candidate_manifest["five_epoch_prerequisite"] = c2_5_summary
    report = compare_cumulative_candidate_lanes(
        predecessor_manifest,
        predecessor_curve,
        candidate_manifest,
        candidate_curve,
        candidate_lane="metric-loss",
        epochs=20,
        control_manifest=_manifest("control", control_curve),
        control_curve=control_curve,
    )
    assert report["checks"]["control_saturation_reduction_ge_90pct"] is True
    assert report["checks"]["predecessor_saturation_rule_passed"] is False
    assert report["passed"] is False
    assert report["selected_candidate"] is None
    assert report["next_lane"] == "range-penalty"


def test_depth_forward_lane_is_bitwise_equal_and_restores_vendor_method():
    torch.manual_seed(1)
    head = Depth(c_mid=16, ch=(4, 8, 16)).eval()
    inputs = [
        torch.randn(1, 4, 8, 16),
        torch.randn(1, 8, 4, 8),
        torch.randn(1, 16, 2, 4),
    ]
    original = Depth.forward
    reference = head([value.clone() for value in inputs])
    with depth_forward_lane("clamp-ste") as contract:
        candidate = head([value.clone() for value in inputs])
        assert contract["patched"] is True
        assert Depth.forward is not original
    assert Depth.forward is original
    assert torch.equal(candidate, reference)


def test_loaded_head_forward_and_gradient_contract():
    head = Depth(c_mid=16, ch=(4, 8, 16))
    report = verify_forward_and_gradient_contract(head)
    assert report["comparisons"]["train"]["torch_equal"] is True
    assert report["comparisons"]["eval"]["torch_equal"] is True
    assert report["straight_through_gradient"] == [1.0, 1.0, 1.0]


def test_official_checkpoint_uses_the_same_verified_load_and_head_path():
    candidates = []
    if os.environ.get("TINYMONODEPTH_OFFICIAL_PT"):
        candidates.append(Path(os.environ["TINYMONODEPTH_OFFICIAL_PT"]))
    candidates.extend(
        [
            Path(__file__).resolve().parents[1] / "artifacts/weights/yolo26n-depth.pt",
            Path(__file__).resolve().parents[2] / "tinymonodepth/artifacts/weights/yolo26n-depth.pt",
        ]
    )
    checkpoint = next((path for path in candidates if path.is_file()), None)
    if checkpoint is None:
        pytest.skip("official yolo26n-depth.pt is not available for the integration check")

    model, calibration_reset, report = _load_verified_official_depth_model(checkpoint)
    assert model.task == "depth"
    assert calibration_reset["source"] == {"cal_a": 1.0, "cal_b": -0.19384765625}
    assert calibration_reset["training"] == {"cal_a": 1.0, "cal_b": 0.0}
    heads = [module for module in model.model.modules() if isinstance(module, Depth)]
    assert len(heads) == 1
    assert report["comparisons"]["train"]["shape"] == [1, 1, 88, 160]
    assert report["comparisons"]["train"]["torch_equal"] is True
    assert report["comparisons"]["eval"]["torch_equal"] is True


def test_depth_forward_lane_restores_after_exception():
    original = Depth.forward
    with pytest.raises(RuntimeError, match="boom"):
        with depth_forward_lane("clamp-ste"):
            raise RuntimeError("boom")
    assert Depth.forward is original


def test_training_overrides_freeze_native_five_epoch_contract(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="clamp-ste",
        source_commit="a" * 40,
    )
    overrides = training_overrides(config, _source_audit())
    assert overrides["epochs"] == STAGE_C_EPOCHS
    assert overrides["batch"] == STAGE_C_BATCH
    assert overrides["nbs"] == STAGE_C_BATCH
    assert overrides["imgsz"] == 640
    assert overrides["rect"] is False
    assert overrides["augment"] is False
    assert overrides["amp"] is False
    assert overrides["save_period"] == 1
    assert overrides["_stage_c_lane"] == "clamp-ste"
    assert overrides["_stage_c_epochs"] == STAGE_C_EPOCHS
    assert overrides["_stage_c_membership"] == {
        "train": "train-membership",
        "val": "val-membership",
    }


def test_stage_c_trainer_binding_keeps_private_metadata_out_of_yolo_train_config(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="control",
        source_commit="a" * 40,
    )
    overrides = training_overrides(config, _source_audit())
    trainer_factory, public = _bind_stage_c_trainer(overrides)
    assert not any(key.startswith("_") for key in public)
    # This is the same public argument validation Model.train performs before
    # constructing a trainer; private Stage-C metadata must never reach it.
    args = get_cfg(DEFAULT_CFG, public)
    assert args.epochs == STAGE_C_EPOCHS
    assert args.batch == STAGE_C_BATCH
    assert trainer_factory.keywords == {
        "_stage_c_cache_dir": str((tmp_path / "run" / "cache").resolve()),
        "_stage_c_membership": {"train": "train-membership", "val": "val-membership"},
        "_stage_c_lane": "control",
        "_stage_c_epochs": STAGE_C_EPOCHS,
    }


def test_stage_c_trainer_binding_rejects_missing_private_metadata(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="control",
        source_commit="a" * 40,
    )
    overrides = training_overrides(config, _source_audit())
    del overrides["_stage_c_lane"]
    with pytest.raises(ValueError, match="missing private key _stage_c_lane"):
        _bind_stage_c_trainer(overrides)


def test_training_overrides_reject_multi_device(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0,1",
        lane="control",
        source_commit="a" * 40,
    )
    with pytest.raises(ValueError, match="forbids DDP"):
        training_overrides(config, _source_audit())


def test_training_overrides_reject_wrong_single_device(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="1",
        lane="control",
        source_commit="a" * 40,
    )
    with pytest.raises(ValueError, match="frozen CUDA device 0"):
        training_overrides(config, _source_audit())


def test_training_overrides_freeze_twenty_epoch_extension(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="control",
        source_commit="a" * 40,
        epochs=20,
    )
    overrides = training_overrides(config, _source_audit())
    assert overrides["epochs"] == 20
    assert overrides["_stage_c_epochs"] == 20
    assert overrides["resume"] is False


def test_training_overrides_reject_unfrozen_epoch_count(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="control",
        source_commit="a" * 40,
        epochs=10,
    )
    with pytest.raises(ValueError, match="epochs must be one of"):
        training_overrides(config, _source_audit())


def test_five_epoch_gate_passes_only_both_improvement_thresholds():
    rows = _rows(BASELINE["epe_m"] * 0.89, BASELINE["rmse_m"] * 0.69)
    gate = evaluate_five_epoch_gate(rows)
    assert gate["passed"] is True
    assert all(gate["checks"].values())


def test_five_epoch_gate_fails_rmse_threshold():
    rows = _rows(BASELINE["epe_m"] * 0.89, BASELINE["rmse_m"] * 0.71)
    gate = evaluate_five_epoch_gate(rows)
    assert gate["passed"] is False
    assert gate["checks"]["raw_epe_improvement_ge_10pct"] is True
    assert gate["checks"]["raw_rmse_improvement_ge_30pct"] is False


def test_five_epoch_gate_rejects_missing_epoch():
    with pytest.raises(ValueError, match="epoch set drift"):
        evaluate_five_epoch_gate(_rows(1.0, 1.0)[:-1])


def test_stage_c_gate_rejects_nonfinite_true_head_logits_hidden_from_saturation_count():
    rows = _rows(1.0, 1.0)
    rows[-1]["true_head_finite_count"] -= 1
    with pytest.raises(ValueError, match="true-head non-finite logits"):
        evaluate_five_epoch_gate(rows)


def test_stage_c_gate_rejects_per_scene_true_head_finite_count_drift():
    rows = _rows(1.0, 1.0)
    scene = next(iter(SOURCE_SCENE_COUNTS["val"]))
    rows[-1]["per_scene"][scene]["true_head_finite_count"] -= 1
    with pytest.raises(ValueError, match="scene finite/count drift"):
        evaluate_five_epoch_gate(rows)


def test_twenty_epoch_gate_passes_single_lane_eligibility():
    rows = _rows(
        TWENTY_EPOCH_EPE_MAX_M,
        TWENTY_EPOCH_RMSE_MAX_M,
        epochs=max(STAGE_C_EPOCH_CHOICES),
    )
    gate = evaluate_twenty_epoch_gate(rows)
    assert gate["passed"] is None
    assert gate["status"] == "pending_matched_comparison"
    assert gate["eligibility_passed"] is True
    assert all(gate["checks"].values())
    assert gate["comparative_checks_pending"]


def test_twenty_epoch_gate_requires_complete_scenes():
    rows = _rows(1.0, 2.0, epochs=20)
    rows[-1]["per_scene"].pop("floor19_2_front_val")
    with pytest.raises(ValueError, match="true-head scene set drift"):
        evaluate_twenty_epoch_gate(rows)


def test_parser_defaults_to_five_and_accepts_twenty_epochs():
    common = [
        "--model",
        "model.pt",
        "--data",
        "data.yaml",
        "--output-dir",
        "run",
        "--device",
        "0",
        "--lane",
        "control",
        "--source-commit",
        "a" * 40,
    ]
    assert build_parser().parse_args(common).epochs == 5
    assert build_parser().parse_args([*common, "--epochs", "20"]).epochs == 20
    parsed = build_parser().parse_args(
        [*common, "--lane", "metric-loss", "--epochs", "20", "--five-epoch-decision", "matched5.json"]
    )
    assert parsed.five_epoch_decision == Path("matched5.json")
    with pytest.raises(SystemExit):
        build_parser().parse_args([*common, "--epochs", "10"])


def test_run_stage_c_rejects_candidate_twenty_epochs_without_matched_five_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity())
    with pytest.raises(ValueError, match="requires --five-epoch-decision"):
        run_stage_c(
            RunConfig(
                model=tmp_path / "model.pt",
                data=tmp_path / "data.yaml",
                output_dir=tmp_path / "run",
                device="0",
                lane="metric-loss",
                source_commit="a" * 40,
                epochs=20,
            )
        )
    assert not (tmp_path / "run").exists()


def test_run_stage_c_rejects_wrong_runtime_before_creating_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity())
    wrong_environment = {
        "python": "3.12.3 (test build)",
        "executable": "/tmp/.venv/bin/python",
        "platform": "Linux-test",
        "torch": "2.13.0+cu130",
        "torch_cuda": "13.0",
        "cuda_available": True,
        "cuda_devices": ["wrong GPU"],
        "ultralytics": "8.4.130",
    }
    with pytest.raises(ValueError, match="frozen environment drift"):
        run_stage_c(
            RunConfig(
                model=tmp_path / "model.pt",
                data=tmp_path / "data.yaml",
                output_dir=tmp_path / "run",
                device="0",
                lane="control",
                source_commit="a" * 40,
            ),
            environment_reader=lambda: wrong_environment,
        )
    assert not (tmp_path / "run").exists()


def test_environment_identity_uses_exact_json_scalar_types():
    """Runtime library versions must not leak str subclasses into strict manifests."""
    environment = _environment()
    assert type(environment["python"]) is str
    assert type(environment["executable"]) is str
    assert type(environment["platform"]) is str
    assert type(environment["torch"]) is str
    assert environment["torch_cuda"] is None or type(environment["torch_cuda"]) is str
    assert type(environment["cuda_available"]) is bool
    assert type(environment["cuda_devices"]) is list
    assert all(type(device) is str for device in environment["cuda_devices"])
    assert type(environment["ultralytics"]) is str


def test_twenty_epoch_comparator_passes_exact_saturation_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.1, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is True
    assert report["saturation"]["reduction"] == pytest.approx(0.90)
    assert report["selected_candidate"] == "clamp-ste"
    assert report["next_lane"] is None


def test_twenty_epoch_comparator_handles_zero_control_saturation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    control_rows[-1]["true_head_ge_5_count"] = 0
    candidate_rows[-1]["true_head_ge_5_count"] = 0
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is True
    assert report["saturation"]["reduction"] is None
    assert report["saturation"]["comparison_mode"] == "both_zero"


def test_twenty_epoch_comparator_fails_nonzero_candidate_when_control_is_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    control_rows[-1]["true_head_ge_5_count"] = 0
    candidate_rows[-1]["true_head_ge_5_count"] = 1
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is False
    assert report["checks"]["true_head_saturation_reduction_ge_90pct"] is False
    assert report["saturation"]["reduction"] is None
    assert report["saturation"]["comparison_mode"] == "control_zero_candidate_nonzero"


def test_twenty_epoch_comparator_rejects_unmatched_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve)
    candidate_manifest["effective_overrides"]["seed"] = 43
    with pytest.raises(ValueError, match="override drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


@pytest.mark.parametrize("missing_surface", ["source_code", "environment", "splits"])
def test_twenty_epoch_comparator_rejects_two_sided_missing_identity(
    missing_surface: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve)
    for manifest in (control_manifest, candidate_manifest):
        if missing_surface == "splits":
            manifest["source_audit"]["splits"] = {}
        else:
            manifest[missing_surface] = {}
    with pytest.raises(ValueError, match="drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_two_sided_seed_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve)
    control_manifest["effective_overrides"]["seed"] = 43
    candidate_manifest["effective_overrides"]["seed"] = 43
    with pytest.raises(ValueError, match="optimization override drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_two_sided_forged_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve)
    forged = {
        "commit": "b" * 40,
        "git_head": "b" * 40,
        "commit_verified": True,
        "files": {path: hashlib.sha256(f"forged-{path}".encode()).hexdigest() for path in SOURCE_IDENTITY_PATHS},
        "root": "/forged-source",
    }
    control_manifest["source_code"] = forged
    candidate_manifest["source_code"] = dict(forged)
    with pytest.raises(ValueError, match="not trusted"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_curve_checkpoint_sha_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    candidate_curve["rows"][4]["checkpoint_sha256"] = candidate_curve["rows"][3]["checkpoint_sha256"]
    with pytest.raises(ValueError, match="curve/checkpoint binding drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_trainer_epoch_record_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    control_manifest["trainer"]["epoch_records"][7]["ema_updates"] += 1
    with pytest.raises(ValueError, match="trainer epoch record 7 drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_extra_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    control_manifest["checkpoints"].append(dict(control_manifest["checkpoints"][-1]))
    with pytest.raises(ValueError, match="checkpoint set drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_lane_execution_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    candidate_manifest = _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve)
    candidate_manifest["lane_contract"]["patched"] = False
    with pytest.raises(ValueError, match="lane execution contract drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_saturation_denominator_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_total_count"] = 999
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    with pytest.raises(ValueError, match="denominator drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_fails_scene_and_saturation_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 11
    candidate_rows[-1]["per_scene"]["floor19_2_front_val"].update(
        {"epe_m": 1.0, "rmse_m": 2.21}
    )
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is False
    assert report["checks"]["true_head_saturation_reduction_ge_90pct"] is False
    assert report["checks"]["both_scene_epe_strictly_improve"] is False
    assert report["checks"]["no_scene_rmse_regression_gt_10pct"] is False
    assert report["selected_candidate"] is None
    assert report["next_lane"] == "metric-loss"


def test_twenty_epoch_comparator_uses_ineligible_control_only_as_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(TWENTY_EPOCH_EPE_MAX_M + 0.01, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _valid_clamp20_manifest(tmp_path, monkeypatch, candidate_curve),
        candidate_curve,
    )
    assert report["reference_eligibility"]["control"] is False
    assert report["checks"]["candidate_eligibility_passed"] is True
    assert report["passed"] is True
    assert report["selected_candidate"] == "clamp-ste"
    assert report["next_lane"] is None
    assert report["stop_reason"] is None


def test_twenty_epoch_comparison_writer_hashes_inputs_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    auth = _build_c1_20_failed_lineage(tmp_path / "auth", monkeypatch)
    candidate_manifest = _manifest("clamp-ste", candidate_curve, epochs=20)
    candidate_manifest["five_epoch_prerequisite"] = deepcopy(auth["c1_5_summary"])
    payloads = {
        "control_manifest": _manifest("control", control_curve),
        "control_curve": control_curve,
        "candidate_manifest": candidate_manifest,
        "candidate_curve": candidate_curve,
    }
    paths = {}
    for name, payload in payloads.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths[name] = path
    monkeypatch.setattr(
        "tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity()
    )
    output = tmp_path / "decision" / "matched20.json"
    report = write_twenty_epoch_comparison(
        paths["control_manifest"],
        paths["control_curve"],
        paths["candidate_manifest"],
        paths["candidate_curve"],
        output,
        five_epoch_decision_path=auth["c1_5"],
    )
    assert report["passed"] is True
    assert output.is_file()
    assert all(item["sha256"] for item in report["inputs"].values())
    with pytest.raises(FileExistsError, match="already exists"):
        write_twenty_epoch_comparison(
            paths["control_manifest"],
            paths["control_curve"],
            paths["candidate_manifest"],
            paths["candidate_curve"],
            output,
            five_epoch_decision_path=auth["c1_5"],
        )


def test_cumulative_five_epoch_writer_and_twenty_epoch_prerequisite_are_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    predecessor_curve = _curve("control", _rows(1.0, 1.0, epochs=5))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 1.0, epochs=5))
    predecessor_curve["rows"][-1]["true_head_ge_5_count"] = 100
    candidate_curve["rows"][-1]["true_head_ge_5_count"] = 50
    payloads = {
        "predecessor_manifest": _manifest("control", predecessor_curve),
        "predecessor_curve": predecessor_curve,
        "candidate_manifest": _manifest("clamp-ste", candidate_curve),
        "candidate_curve": candidate_curve,
    }
    paths = {}
    for name, payload in payloads.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths[name] = path
    monkeypatch.setattr(
        "tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity()
    )
    output = tmp_path / "decision" / "matched-clamp5.json"
    report = write_cumulative_candidate_comparison(
        paths["predecessor_manifest"],
        paths["predecessor_curve"],
        paths["candidate_manifest"],
        paths["candidate_curve"],
        output,
        candidate_lane="clamp-ste",
        epochs=5,
    )
    assert report["passed"] is True
    prerequisite = verify_five_epoch_prerequisite(
        output,
        candidate_lane="clamp-ste",
        trusted_source_identity=_trusted_source_identity(),
    )
    assert prerequisite["passed"] is True
    assert prerequisite["candidate_lane"] == "clamp-ste"
    with pytest.raises(FileExistsError, match="already exists"):
        write_cumulative_candidate_comparison(
            paths["predecessor_manifest"],
            paths["predecessor_curve"],
            paths["candidate_manifest"],
            paths["candidate_curve"],
            output,
            candidate_lane="clamp-ste",
            epochs=5,
        )

    tampered = json.loads(output.read_text(encoding="utf-8"))
    tampered["passed"] = False
    tampered_path = tmp_path / "tampered-decision.json"
    tampered_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match recomputed inputs"):
        verify_five_epoch_prerequisite(
            tampered_path,
            candidate_lane="clamp-ste",
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r7_reference_prerequisite_is_file_backed_failed_but_eligible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    decision = json.loads(reference["decision"].read_text(encoding="utf-8"))
    assert set(decision["inputs"]) == {
        "predecessor_manifest",
        "predecessor_curve",
        "candidate_manifest",
        "candidate_curve",
    }
    summary = reference["summary"]
    assert summary["path"] == str(reference["decision"].resolve())
    assert summary["sha256"] == hashlib.sha256(reference["decision"].read_bytes()).hexdigest()
    assert summary["candidate_lane"] == "clamp-ste"
    assert summary["predecessor_lane"] == "control"
    assert summary["passed"] is False
    assert summary["selected_candidate"] is None
    assert summary["reference_extension_authorized"] is True
    assert summary["candidate_absolute_eligibility"] is True
    assert summary["next_lane"] == "clamp-ste"
    assert summary["next_epochs"] == 20
    assert summary["transition_kind"] == "reference-extension"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passed", True),
        ("candidate_absolute_eligibility", False),
        ("reference_extension_authorized", False),
        ("selected_candidate", "clamp-ste"),
        ("next_lane", "metric-loss"),
        ("next_epochs", 5),
        ("next_epochs", 20.0),
        ("transition_kind", "next-lane"),
        ("candidate_lane", "metric-loss"),
        ("epochs", 20),
    ],
)
def test_r7_reference_prerequisite_rejects_tampered_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    payload = json.loads(reference["decision"].read_text(encoding="utf-8"))
    payload[field] = value
    tampered = _write_fixture_json(tmp_path / f"tampered-{field}.json", payload)
    with pytest.raises(ValueError):
        verify_reference_prerequisite(
            tampered,
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r7_reference_prerequisite_rejects_source_identity_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    wrong_source = _trusted_source_identity()
    wrong_source["commit"] = "b" * 40
    wrong_source["git_head"] = "b" * 40
    with pytest.raises(ValueError, match="source identity|source commit"):
        verify_reference_prerequisite(
            reference["decision"],
            trusted_source_identity=wrong_source,
        )


@pytest.mark.parametrize("missing_field", ["five_epoch_prerequisite", "reference_prerequisite"])
def test_r7_manifest_requires_explicit_lineage_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_field: str,
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    candidate_manifest = deepcopy(reference["clamp5"][2])
    candidate_manifest.pop(missing_field)
    with pytest.raises(ValueError, match=f"missing {missing_field} field"):
        compare_cumulative_candidate_lanes(
            reference["control5"][2],
            reference["control5"][3],
            candidate_manifest,
            reference["clamp5"][3],
            candidate_lane="clamp-ste",
            epochs=5,
        )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("source_audit.schema_version", 1.0),
        ("source_audit.train_val_overlap", False),
        ("lane_contract.patched", 1),
        ("forward_gradient_contract.ste_raw_redecode_equal", 1),
        ("forward_gradient_contract.comparisons.train.torch_equal", 1),
        ("training_contract.test_split_opened", 0),
        ("step0.train_args.imgsz", 768.0),
        ("trainer.pipeline_build_count", 1.0),
        ("trainer.loader_audit.train.augment", 0),
    ],
)
def test_r7_manifest_rejects_type_coercion_tamper(path: str, value: object):
    """Schema proofs must reject bool/int/float substitutions with equal values."""
    curve = _curve("clamp-ste", _rows(1.0, 1.0, epochs=5))
    manifest = _manifest("clamp-ste", curve, epochs=5)
    target = manifest
    pieces = path.split(".")
    for piece in pieces[:-1]:
        target = target[piece]
    target[pieces[-1]] = value
    control_curve = _curve("control", _rows(1.0, 1.0, epochs=5))
    with pytest.raises(ValueError):
        compare_cumulative_candidate_lanes(
            _manifest("control", control_curve),
            control_curve,
            manifest,
            curve,
            candidate_lane="clamp-ste",
            epochs=5,
        )


@pytest.mark.parametrize("passing", [True, False])
def test_r7_reference_c1_20_writer_and_recursive_recompute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    passing: bool,
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    root = tmp_path / ("reference-c1-20-pass" if passing else "reference-c1-20-fail")
    control20 = _materialize_lineage_run(
        root,
        "control",
        epochs=20,
        epe=1.2,
        rmse=2.0,
        saturation_count=100,
    )
    candidate20 = _materialize_lineage_run(
        root,
        "clamp-ste",
        epochs=20,
        epe=0.9 if passing else 1.1,
        rmse=2.0,
        saturation_count=10 if passing else 20,
        reference_only=True,
        reference_prerequisite=reference["summary"],
    )
    output = root / "reference-c1-20-decision.json"
    report = write_twenty_epoch_comparison(
        control20[0],
        control20[1],
        candidate20[0],
        candidate20[1],
        output,
        reference_decision_path=reference["decision"],
    )
    assert report["reference_only"] is True
    assert report["reference_prerequisite"] == reference["summary"]
    assert report["inputs"]["reference_decision"]["path"] == str(reference["decision"].resolve())
    assert report["inputs"]["reference_decision"]["sha256"] == hashlib.sha256(
        reference["decision"].read_bytes()
    ).hexdigest()
    if passing:
        assert report["passed"] is True
        assert report["selected_candidate"] == "clamp-ste"
        assert report["next_lane"] is None
        with pytest.raises(ValueError, match="failed direct-predecessor|passed"):
            verify_predecessor_decision(
                output,
                current_lane="metric-loss",
                current_epochs=5,
                trusted_source_identity=_trusted_source_identity(),
            )
    else:
        assert report["passed"] is False
        assert report["selected_candidate"] is None
        assert report["next_lane"] == "metric-loss"
        assert report["next_epochs"] == 5
        predecessor = verify_predecessor_decision(
            output,
            current_lane="metric-loss",
            current_epochs=5,
            trusted_source_identity=_trusted_source_identity(),
        )
        assert predecessor["passed"] is False
        assert predecessor["predecessor_lane"] == "clamp-ste"

    recomputed_path, recomputed = _recompute_decision_file(
        output,
        trusted_source_identity=_trusted_source_identity(),
    )
    assert recomputed_path == output.resolve()
    recorded = dict(report)
    recorded.pop("created_at")
    recorded.pop("inputs")
    assert recorded == recomputed


def test_r7_c1_20_decision_requires_explicit_epoch_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A dedicated C1-20 decision must not recover a deleted epoch from its lane."""
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    root = tmp_path / "reference-epoch-field"
    control20 = _materialize_lineage_run(
        root, "control", epochs=20, epe=1.2, rmse=2.0, saturation_count=100
    )
    candidate20 = _materialize_lineage_run(
        root,
        "clamp-ste",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=20,
        reference_only=True,
        reference_prerequisite=reference["summary"],
    )
    output = root / "decision.json"
    write_twenty_epoch_comparison(
        control20[0],
        control20[1],
        candidate20[0],
        candidate20[1],
        output,
        reference_decision_path=reference["decision"],
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload.pop("epochs")
    tampered = _write_fixture_json(root / "missing-epochs.json", payload)
    with pytest.raises(ValueError, match="epoch count is missing"):
        _recompute_decision_file(
            tampered,
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r7_reference_writer_requires_exactly_one_authority_and_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    root = tmp_path / "reference-writer-contract"
    control20 = _materialize_lineage_run(
        root, "control", epochs=20, epe=1.2, rmse=2.0, saturation_count=100
    )
    reference_candidate = _materialize_lineage_run(
        root,
        "clamp-ste",
        epochs=20,
        epe=0.9,
        rmse=2.0,
        saturation_count=10,
        reference_only=True,
        reference_prerequisite=reference["summary"],
    )
    normal_candidate = _materialize_lineage_run(
        root / "normal",
        "clamp-ste",
        epochs=20,
        epe=0.9,
        rmse=2.0,
        saturation_count=10,
    )
    # A reference candidate cannot silently carry the normal authority edge.
    with pytest.raises(ValueError, match="forbids five_epoch_decision"):
        write_twenty_epoch_comparison(
            control20[0],
            control20[1],
            reference_candidate[0],
            reference_candidate[1],
            root / "both.json",
            five_epoch_decision_path=reference["decision"],
            reference_decision_path=reference["decision"],
        )
    with pytest.raises(ValueError, match="requires reference_decision_path"):
        write_twenty_epoch_comparison(
            control20[0],
            control20[1],
            reference_candidate[0],
            reference_candidate[1],
            root / "missing-reference.json",
        )
    with pytest.raises(ValueError, match="forbids reference_decision_path"):
        write_twenty_epoch_comparison(
            control20[0],
            control20[1],
            normal_candidate[0],
            normal_candidate[1],
            root / "normal-reference.json",
            reference_decision_path=reference["decision"],
        )
    assert not (root / "both.json").exists()
    assert not (root / "missing-reference.json").exists()
    assert not (root / "normal-reference.json").exists()


def test_r7_reference_decision_tamper_and_cycle_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reference = _build_c1_reference_lineage(tmp_path, monkeypatch)
    root = tmp_path / "reference-tamper"
    control20 = _materialize_lineage_run(
        root, "control", epochs=20, epe=1.2, rmse=2.0, saturation_count=100
    )
    candidate20 = _materialize_lineage_run(
        root,
        "clamp-ste",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=20,
        reference_only=True,
        reference_prerequisite=reference["summary"],
    )
    output = root / "decision.json"
    write_twenty_epoch_comparison(
        control20[0],
        control20[1],
        candidate20[0],
        candidate20[1],
        output,
        reference_decision_path=reference["decision"],
    )

    # The recursion guard is fail-closed even when called with an active path.
    with pytest.raises(ValueError, match="lineage cycle"):
        _recompute_decision_file(
            output,
            trusted_source_identity=_trusted_source_identity(),
            _decision_stack=frozenset({str(output.resolve())}),
        )

    original_reference = reference["decision"].read_bytes()
    reference["decision"].write_bytes(original_reference + b" ")
    with pytest.raises(ValueError, match="SHA mismatch"):
        _recompute_decision_file(
            output,
            trusted_source_identity=_trusted_source_identity(),
        )
    reference["decision"].write_bytes(original_reference)

    original_candidate_curve = candidate20[1].read_bytes()
    candidate20[1].write_bytes(original_candidate_curve + b" ")
    with pytest.raises(ValueError, match="SHA mismatch"):
        _recompute_decision_file(
            output,
            trusted_source_identity=_trusted_source_identity(),
        )
    candidate20[1].write_bytes(original_candidate_curve)

    tampered = json.loads(output.read_text(encoding="utf-8"))
    tampered["inputs"]["five_epoch_decision"] = tampered["inputs"]["reference_decision"]
    tampered_path = _write_fixture_json(root / "tampered-input-set.json", tampered)
    with pytest.raises(ValueError, match="input set drift"):
        _recompute_decision_file(
            tampered_path,
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r7_parser_rejects_both_authority_options():
    common = [
        "--model",
        "model.pt",
        "--data",
        "data.yaml",
        "--output-dir",
        "run",
        "--device",
        "0",
        "--lane",
        "clamp-ste",
        "--epochs",
        "20",
        "--source-commit",
        "a" * 40,
    ]
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                *common,
                "--five-epoch-decision",
                "five.json",
                "--reference-decision",
                "reference.json",
            ]
        )


@pytest.mark.parametrize(
    "lane,epochs,reference_epochs",
    [("metric-loss", 20, 5), ("clamp-ste", 5, 5)],
)
def test_r7_runtime_rejects_invalid_reference_before_output_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
    epochs: int,
    reference_epochs: int,
):
    monkeypatch.setattr("tinymonodepth.stage_c.source_code_identity", lambda _commit: _trusted_source_identity())
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="reference-decision is allowed only"):
        run_stage_c(
            RunConfig(
                model=tmp_path / "model.pt",
                data=tmp_path / "data.yaml",
                output_dir=output,
                device="0",
                lane=lane,
                source_commit="a" * 40,
                epochs=epochs,
                reference_decision=tmp_path / f"reference-{reference_epochs}.json",
            )
        )
    assert not output.exists()


def test_clean_process_checkpoint_portability_requires_training_only_state_to_be_stripped(tmp_path: Path):
    head = Depth(c_mid=16, ch=(4, 8, 16))
    head.criterion = None
    clean_path = tmp_path / "clean.pt"
    torch.save({"ema": head}, clean_path)
    report = _verify_clean_checkpoint_load(clean_path)
    assert report["loaded"] is True
    assert report["criterion_none"] is True
    assert report["repository_importable"] is False
    assert report["site_pth_processed"] is False

    head.repo_owned_state = RunConfig(
        model=Path("model.pt"),
        data=Path("data.yaml"),
        output_dir=Path("run"),
        device="0",
        lane="metric-loss",
        source_commit="a" * 40,
    )
    repo_owned_path = tmp_path / "repo-owned.pt"
    torch.save({"ema": head}, repo_owned_path)
    with pytest.raises(subprocess.CalledProcessError):
        _verify_clean_checkpoint_load(repo_owned_path)
    del head.repo_owned_state

    head.criterion = StageCCumulativeDepthLoss(_LossModel(), "metric-loss")
    dirty_path = tmp_path / "dirty.pt"
    torch.save({"ema": head}, dirty_path)
    with pytest.raises(subprocess.CalledProcessError):
        _verify_clean_checkpoint_load(dirty_path)


def test_results_csv_requires_exact_lane_specific_custom_columns(tmp_path: Path):
    path = tmp_path / "results.csv"
    path.write_text(
        "epoch,time,train/dlog_loss,train/dgrad_loss,train/dmetric_loss,lr/pg0\n"
        + "".join(f"{epoch + 1},1.0,0.5,0.25,0.125,0.0001\n" for epoch in range(5)),
        encoding="utf-8",
    )
    report = _audit_results_csv(path, "metric-loss", 5)
    assert report["row_count"] == 5
    assert report["required_loss_columns"][-1] == "train/dmetric_loss"
    path.write_text(path.read_text(encoding="utf-8").replace("lr/pg0", "train/drange_loss,lr/pg0"), encoding="utf-8")
    with pytest.raises(ValueError, match="custom loss-column drift"):
        _audit_results_csv(path, "metric-loss", 5)


def test_source_code_identity_requires_full_lowercase_commit():
    with pytest.raises(ValueError, match="40-hex"):
        source_code_identity("7478a06")


def test_source_code_identity_rejects_non_head_commit():
    with pytest.raises(ValueError, match="HEAD mismatch"):
        source_code_identity("a" * 40)


def test_r6_c2_authorization_requires_failed_c1_20_and_writer_binds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C2-5 and C2-20 may start only after a recomputed failed C1-20 decision."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)

    bound5 = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    bound20 = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=20,
        trusted_source_identity=_trusted_source_identity(),
    )
    assert bound5["decision_epochs"] == bound20["decision_epochs"] == 20
    assert bound5["predecessor_lane"] == "clamp-ste"
    assert bound5["passed"] is False

    # A C1-5 promotion decision is not an authorization for C2.
    with pytest.raises(ValueError, match="20-epoch|failed direct-predecessor|decision"):
        verify_predecessor_decision(
            c1["c1_5"],
            current_lane="metric-loss",
            current_epochs=5,
            trusted_source_identity=_trusted_source_identity(),
        )

    c2_decision, c2_report, _ = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=False)
    assert c2_report["inputs"]["predecessor_decision"]["path"] == str(c1["c1_20"].resolve())
    assert c2_report["inputs"]["predecessor_decision"]["sha256"] == hashlib.sha256(
        c1["c1_20"].read_bytes()
    ).hexdigest()
    assert c2_report["predecessor_decision"]["decision_epochs"] == 20
    assert c2_decision.is_file()


def test_r6_recursive_decision_and_bound_input_tamper_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Decision bytes, recursively bound inputs, and embedded summaries are all authenticated."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_decision, _, c2_metric5 = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=False)

    original_c1 = c1["c1_20"].read_bytes()
    tampered_c1 = json.loads(original_c1.decode(encoding="utf-8"))
    tampered_c1["checks"]["true_head_saturation_reduction_ge_90pct"] = True
    c1["c1_20"].write_text(json.dumps(tampered_c1, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match recomputed inputs|SHA mismatch"):
        verify_predecessor_decision(
            c2_decision,
            current_lane="range-penalty",
            current_epochs=5,
            trusted_source_identity=_trusted_source_identity(),
        )
    c1["c1_20"].write_bytes(original_c1)

    # The C1 decision's own curve input is recursively reopened before C2 is trusted.
    c1_curve = c1["clamp20"][1]
    original_curve = c1_curve.read_bytes()
    c1_curve.write_bytes(original_curve + b" ")
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_predecessor_decision(
            c2_decision,
            current_lane="range-penalty",
            current_epochs=5,
            trusted_source_identity=_trusted_source_identity(),
        )
    c1_curve.write_bytes(original_curve)

    # Mutating only the summary copied into the candidate manifest cannot bypass
    # the decision's candidate-manifest SHA binding.
    original_manifest = c2_metric5[0].read_bytes()
    summary_tampered = json.loads(original_manifest.decode(encoding="utf-8"))
    summary_tampered["predecessor_decision"]["passed"] = True
    c2_metric5[0].write_text(
        json.dumps(summary_tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_predecessor_decision(
            c2_decision,
            current_lane="range-penalty",
            current_epochs=5,
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r6_c3_5_from_failed_c2_5_is_diagnostic_only_and_cannot_authorize_c3_20(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failed C2-5 may be used for a diagnostic C3-5 run only."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_decision, c2_report, c2_metric5 = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=False)
    assert c2_report["passed"] is False

    c2_summary = verify_predecessor_decision(
        c2_decision,
        current_lane="range-penalty",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    assert c2_summary["diagnostic_only"] is True
    range5 = _materialize_lineage_run(
        tmp_path / "c3-5-diagnostic",
        "range-penalty",
        epochs=5,
        epe=1.1,
        rmse=1.0,
        saturation_count=40,
        predecessor_decision=c2_summary,
    )
    c3_5_decision = tmp_path / "c3-5-diagnostic.json"
    c3_5_report = write_cumulative_candidate_comparison(
        c2_metric5[0],
        c2_metric5[1],
        range5[0],
        range5[1],
        c3_5_decision,
        candidate_lane="range-penalty",
        epochs=5,
        predecessor_decision_path=c2_decision,
    )
    assert c3_5_report["passed"] is True
    assert c3_5_report["diagnostic_only"] is True
    assert c3_5_report["advance_to_20_epochs"] is False
    assert c3_5_report["next_five_epoch_lane"] is None
    assert c3_5_report["stop_reason"]

    with pytest.raises(ValueError, match="20-epoch|diagnostic-only|failed direct-predecessor"):
        verify_predecessor_decision(
            c2_decision,
            current_lane="range-penalty",
            current_epochs=20,
            trusted_source_identity=_trusted_source_identity(),
        )


def test_r6_c3_20_requires_failed_c2_20_and_own_c3_5_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The normal C3-20 path binds C2-20 failure plus an independent C3-5 pass."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_5_decision, c2_5_report, c2_metric5 = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=True)
    assert c2_5_report["passed"] is True
    c2_5_summary = verify_five_epoch_prerequisite(
        c2_5_decision,
        candidate_lane="metric-loss",
        trusted_source_identity=_trusted_source_identity(),
    )

    c1_summary = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=20,
        trusted_source_identity=_trusted_source_identity(),
    )
    metric20 = _materialize_lineage_run(
        tmp_path / "c2-20",
        "metric-loss",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=100,
        predecessor_decision=c1_summary,
        five_epoch_prerequisite=c2_5_summary,
    )
    c2_20_decision = tmp_path / "c2-20.json"
    c2_20_report = write_cumulative_candidate_comparison(
        c1["clamp20"][0],
        c1["clamp20"][1],
        metric20[0],
        metric20[1],
        c2_20_decision,
        candidate_lane="metric-loss",
        epochs=20,
        predecessor_decision_path=c1["c1_20"],
        five_epoch_decision_path=c2_5_decision,
        control_manifest_path=c1["control20"][0],
        control_curve_path=c1["control20"][1],
    )
    assert c2_20_report["passed"] is False
    assert c2_20_report["next_lane"] == "range-penalty"

    c2_20_summary = verify_predecessor_decision(
        c2_20_decision,
        current_lane="range-penalty",
        current_epochs=20,
        trusted_source_identity=_trusted_source_identity(),
    )
    assert c2_20_summary["decision_epochs"] == 20
    assert c2_20_summary["diagnostic_only"] is False

    # C2-5 and C1-20 are not valid direct authorizations for C3-20.
    with pytest.raises(ValueError, match="failed direct-predecessor|20-epoch|lane"):
        verify_predecessor_decision(
            c2_5_decision,
            current_lane="range-penalty",
            current_epochs=20,
            trusted_source_identity=_trusted_source_identity(),
        )
    with pytest.raises(ValueError, match="failed direct-predecessor|lane"):
        verify_predecessor_decision(
            c1["c1_20"],
            current_lane="range-penalty",
            current_epochs=20,
            trusted_source_identity=_trusted_source_identity(),
        )

    # A genuine C3-5 pass is the only five-epoch promotion proof accepted for C3-20.
    range5_summary = verify_predecessor_decision(
        c2_20_decision,
        current_lane="range-penalty",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    range5 = _materialize_lineage_run(
        tmp_path / "c3-5-normal",
        "range-penalty",
        epochs=5,
        epe=0.8,
        rmse=0.8,
        saturation_count=5,
        predecessor_decision=range5_summary,
    )
    c3_5_decision = tmp_path / "c3-5-normal.json"
    c3_5_report = write_cumulative_candidate_comparison(
        c2_metric5[0],
        c2_metric5[1],
        range5[0],
        range5[1],
        c3_5_decision,
        candidate_lane="range-penalty",
        epochs=5,
        predecessor_decision_path=c2_20_decision,
    )
    assert c3_5_report["passed"] is True
    assert c3_5_report["diagnostic_only"] is False
    assert c3_5_report["advance_to_20_epochs"] is True
    c3_5_summary = verify_five_epoch_prerequisite(
        c3_5_decision,
        candidate_lane="range-penalty",
        trusted_source_identity=_trusted_source_identity(),
    )
    assert c3_5_summary["passed"] is True

    range20 = _materialize_lineage_run(
        tmp_path / "c3-20",
        "range-penalty",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=100,
        predecessor_decision=c2_20_summary,
        five_epoch_prerequisite=c3_5_summary,
    )
    c3_20_decision = tmp_path / "c3-20.json"
    c3_20_report = write_cumulative_candidate_comparison(
        metric20[0],
        metric20[1],
        range20[0],
        range20[1],
        c3_20_decision,
        candidate_lane="range-penalty",
        epochs=20,
        predecessor_decision_path=c2_20_decision,
        five_epoch_decision_path=c3_5_decision,
        control_manifest_path=c1["control20"][0],
        control_curve_path=c1["control20"][1],
    )
    assert c3_20_report["inputs"]["predecessor_decision"]["sha256"] == hashlib.sha256(
        c2_20_decision.read_bytes()
    ).hexdigest()


def test_r8_option_b_direct_c2_20_and_c3_20_candidate_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Revision-8 Option B binds direct C2-20 and promotes a passing C3-20."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    source = _trusted_source_identity()
    c1_summary = verify_predecessor_decision(
        c1["c1_20"],
        current_lane="metric-loss",
        current_epochs=20,
        trusted_source_identity=source,
    )

    c2_root = tmp_path / "r8-c2"
    c2_manifest_path, c2_curve_path, c2_manifest, _ = _materialize_lineage_run(
        c2_root,
        "metric-loss",
        epochs=20,
        epe=1.3,
        rmse=2.0,
        saturation_count=150,
        predecessor_decision=c1_summary,
    )
    c2_manifest["direct_20_authorization"] = _direct_20_authorization("a" * 40, "a" * 40)
    c2_manifest["five_epoch_prerequisite"] = None
    c2_manifest_path.write_text(json.dumps(c2_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    c2_decision = c2_root / "c2-20-direct.json"
    c2_report = write_cumulative_candidate_comparison(
        c1["clamp20"][0],
        c1["clamp20"][1],
        c2_manifest_path,
        c2_curve_path,
        c2_decision,
        candidate_lane="metric-loss",
        epochs=20,
        predecessor_decision_path=c1["c1_20"],
        control_manifest_path=c1["control20"][0],
        control_curve_path=c1["control20"][1],
    )
    assert c2_report["passed"] is False
    assert c2_report["next_lane"] == "range-penalty"
    assert c2_report["transition_kind"] == "next-lane"

    c2_summary = verify_predecessor_decision(
        c2_decision, current_lane="range-penalty", current_epochs=20, trusted_source_identity=source
    )
    # The already completed R7 C3-5 run is diagnostic evidence only.  It is
    # bound as a launch proof, never used as a candidate or metric comparator.
    r7_c2_decision, _, r7_c2_metric5 = _build_c2_5_decision(
        tmp_path / "r7-diagnostic", monkeypatch, c1, passing=False
    )
    r7_c2_summary = verify_predecessor_decision(
        r7_c2_decision, current_lane="range-penalty", current_epochs=5,
        trusted_source_identity=source,
    )
    r7_diag_root = tmp_path / "r7-diagnostic-c3"
    r7_diag_c3_5 = _materialize_lineage_run(
        r7_diag_root, "range-penalty", epochs=5, epe=0.8, rmse=0.8,
        saturation_count=0, predecessor_decision=r7_c2_summary,
    )
    r7_diag_decision = r7_diag_root / "r7-c3-5.json"
    r7_diag_report = write_cumulative_candidate_comparison(
        r7_c2_metric5[0], r7_c2_metric5[1], r7_diag_c3_5[0], r7_diag_c3_5[1], r7_diag_decision,
        candidate_lane="range-penalty", epochs=5, predecessor_decision_path=r7_c2_decision,
    )
    assert r7_diag_report["passed"] is True and r7_diag_report["diagnostic_only"] is True
    r7_diag_summary = verify_diagnostic_five_epoch_prerequisite(
        r7_diag_decision, trusted_source_identity=source
    )
    c3_20 = _materialize_lineage_run(
        tmp_path / "r8-c3-20",
        "range-penalty",
        epochs=20,
        epe=1.1,
        rmse=2.0,
        saturation_count=10,
        predecessor_decision=c2_summary,
    )
    c3_20[2]["diagnostic_five_epoch_prerequisite"] = r7_diag_summary
    c3_20[2]["five_epoch_prerequisite"] = None
    c3_20[0].write_text(json.dumps(c3_20[2], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    c3_20_decision = tmp_path / "r8-c3-20.json"
    c3_20_report = write_cumulative_candidate_comparison(
        c2_manifest_path,
        c2_curve_path,
        c3_20[0],
        c3_20[1],
        c3_20_decision,
        candidate_lane="range-penalty",
        epochs=20,
        predecessor_decision_path=c2_decision,
        diagnostic_five_epoch_decision_path=r7_diag_decision,
        control_manifest_path=c1["control20"][0],
        control_curve_path=c1["control20"][1],
    )
    assert c3_20_report["passed"] is True
    assert c3_20_report["selected_candidate"] == "range-penalty"
    assert c3_20_report["transition_kind"] == "select"


def test_r8_direct_c2_20_reads_c1_twenty_candidate_manifest_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C1-20's dedicated candidate_manifest edge is the direct C2 predecessor."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    assert _direct_20_predecessor_source_commit(c1["c1_20"]) == "a" * 40


def test_r8_direct_c2_20_rejects_tampered_authorization_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    source = _trusted_source_identity()
    c1_summary = verify_predecessor_decision(
        c1["c1_20"], current_lane="metric-loss", current_epochs=20, trusted_source_identity=source
    )
    candidate = _materialize_lineage_run(
        tmp_path / "c2", "metric-loss", epochs=20, epe=1.3, rmse=2.0,
        saturation_count=100, predecessor_decision=c1_summary
    )
    candidate[2]["direct_20_authorization"] = _direct_20_authorization("a" * 40, "b" * 40)
    candidate[0].write_text(json.dumps(candidate[2], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="authorization marker|marker drift"):
        write_cumulative_candidate_comparison(
            c1["clamp20"][0], c1["clamp20"][1], candidate[0], candidate[1],
            tmp_path / "c2-decision.json", candidate_lane="metric-loss", epochs=20,
            predecessor_decision_path=c1["c1_20"], control_manifest_path=c1["control20"][0],
            control_curve_path=c1["control20"][1],
        )


def test_r8_diagnostic_prerequisite_sha_tamper_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_decision, _, c2_metric5 = _build_c2_5_decision(tmp_path / "c2", monkeypatch, c1, passing=False)
    c2_summary = verify_predecessor_decision(
        c2_decision, current_lane="range-penalty", current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    c3 = _materialize_lineage_run(
        tmp_path / "c3", "range-penalty", epochs=5, epe=0.8, rmse=0.8,
        saturation_count=0, predecessor_decision=c2_summary,
    )
    diagnostic_decision = tmp_path / "diagnostic.json"
    write_cumulative_candidate_comparison(
        c2_metric5[0], c2_metric5[1], c3[0], c3[1], diagnostic_decision,
        candidate_lane="range-penalty", epochs=5, predecessor_decision_path=c2_decision,
    )
    diagnostic_payload = json.loads(diagnostic_decision.read_text(encoding="utf-8"))
    diagnostic_payload["inputs"]["candidate_manifest"]["sha256"] = "0" * 64
    tampered = tmp_path / "diagnostic-tampered.json"
    tampered.write_text(json.dumps(diagnostic_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_diagnostic_five_epoch_prerequisite(tampered, trusted_source_identity=_trusted_source_identity())


def test_r8_diagnostic_c3_5_prerequisite_is_not_a_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The existing R7 C3-5 result only authorizes a fresh C3-20 launch."""
    c1 = _build_c1_20_failed_lineage(tmp_path, monkeypatch)
    c2_decision, _, c2_metric5 = _build_c2_5_decision(tmp_path, monkeypatch, c1, passing=False)
    c2_summary = verify_predecessor_decision(
        c2_decision,
        current_lane="range-penalty",
        current_epochs=5,
        trusted_source_identity=_trusted_source_identity(),
    )
    c3_5 = _materialize_lineage_run(
        tmp_path / "diag-c3-5",
        "range-penalty",
        epochs=5,
        epe=0.8,
        rmse=0.8,
        saturation_count=0,
        predecessor_decision=c2_summary,
    )
    decision = tmp_path / "diag-c3-5.json"
    report = write_cumulative_candidate_comparison(
        c2_metric5[0], c2_metric5[1], c3_5[0], c3_5[1], decision,
        candidate_lane="range-penalty", epochs=5, predecessor_decision_path=c2_decision,
    )
    assert report["passed"] is True and report["diagnostic_only"] is True
    summary = verify_diagnostic_five_epoch_prerequisite(
        decision, trusted_source_identity=_trusted_source_identity()
    )
    assert summary["revision_8_candidate_extension_authorized"] is True
    assert summary["selected_candidate"] is None
