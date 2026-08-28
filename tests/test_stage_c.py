from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from ultralytics.nn.modules.head import Depth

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
    TWENTY_EPOCH_EPE_MAX_M,
    TWENTY_EPOCH_RMSE_MAX_M,
    UPSTREAM_DEPTH_FORWARD_SHA256,
    RunConfig,
    build_parser,
    compare_twenty_epoch_lanes as _compare_twenty_epoch_lanes,
    depth_forward_lane,
    evaluate_five_epoch_gate,
    evaluate_twenty_epoch_gate,
    straight_through_clamp,
    source_code_identity,
    training_overrides,
    verify_forward_and_gradient_contract,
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
                "true_head_total_count": SOURCE_TRUE_HEAD_TOTAL_COUNT,
                "per_scene": {
                    scene: {
                        "image_count": count,
                        "epe_m": epe,
                        "rmse_m": rmse,
                        "scale_ratio": 1.0,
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


def _manifest(lane: str, curve: dict) -> dict:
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
            epochs=20,
        ),
        source_audit,
    )
    checkpoint_args = {key: value for key, value in overrides.items() if not key.startswith("_")}
    epoch_records = []
    checkpoints = []
    for epoch in range(20):
        updates = (epoch + 1) * 363
        checkpoint_path = f"/{lane}/train/weights/epoch{epoch}.pt"
        checkpoint_sha = _checkpoint_sha(lane, epoch)
        epoch_records.append(
            {
                "epoch_zero_based": epoch,
                "optimizer_updates": updates,
                "ema_updates": updates,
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
                "ultralytics_version": "8.4.130",
                "train_args": checkpoint_args,
            }
        )
    return {
        "status": "completed",
        "lane": lane,
        "phase": "twenty-epoch-extension",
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
        "training_contract": {
            "lane": lane,
            "native_hw": [352, 640],
            "train_rows": SOURCE_COUNTS["train"],
            "val_rows": SOURCE_COUNTS["val"],
            "test_split_opened": False,
            "epochs": 20,
            "batch": 8,
            "nbs": 8,
            "accumulate": 1,
            "updates_per_epoch": 363,
            "optimizer_updates": 7260,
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
            "patched": lane == "clamp-ste",
            "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
            "forward_semantics": "hard clamp [-4,5] then exp",
            "backward_semantics": (
                "identity through clamp" if lane == "clamp-ste" else "official hard-clamp gradient"
            ),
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
        },
        "trainer": {
            "epoch_zero_based": 19,
            "pipeline_build_count": 1,
            "optimizer_updates": 7260,
            "ema_updates": 7260,
            "epoch_records": epoch_records,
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
        "artifacts": {
            "raw_metric_curve_json_sha256": hashlib.sha256(
                (json.dumps(curve, indent=2, sort_keys=True) + "\n").encode()
            ).hexdigest()
        },
    }


def _curve(lane: str, rows: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "protocol": "Stage A raw/native/identity",
        "lane": lane,
        "epochs": 20,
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
    gate = evaluate_twenty_epoch_gate(rows)
    assert gate["passed"] is False
    assert gate["status"] == "ineligible"
    assert gate["eligibility_passed"] is False
    assert gate["checks"]["validation_scenes_complete"] is False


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
    with pytest.raises(SystemExit):
        build_parser().parse_args([*common, "--epochs", "10"])


def test_twenty_epoch_comparator_passes_exact_saturation_boundary():
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.1, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is True
    assert report["saturation"]["reduction"] == pytest.approx(0.90)
    assert report["selected_candidate"] == "clamp-ste"
    assert report["next_lane"] is None


def test_twenty_epoch_comparator_handles_zero_control_saturation():
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    control_rows[-1]["true_head_ge_5_count"] = 0
    candidate_rows[-1]["true_head_ge_5_count"] = 0
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is True
    assert report["saturation"]["reduction"] is None
    assert report["saturation"]["comparison_mode"] == "both_zero"


def test_twenty_epoch_comparator_fails_nonzero_candidate_when_control_is_zero():
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    control_rows[-1]["true_head_ge_5_count"] = 0
    candidate_rows[-1]["true_head_ge_5_count"] = 1
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is False
    assert report["checks"]["true_head_saturation_reduction_ge_90pct"] is False
    assert report["saturation"]["reduction"] is None
    assert report["saturation"]["comparison_mode"] == "control_zero_candidate_nonzero"


def test_twenty_epoch_comparator_rejects_unmatched_metadata():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _manifest("clamp-ste", candidate_curve)
    candidate_manifest["effective_overrides"]["seed"] = 43
    with pytest.raises(ValueError, match="override drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


@pytest.mark.parametrize("missing_surface", ["source_code", "environment", "splits"])
def test_twenty_epoch_comparator_rejects_two_sided_missing_identity(missing_surface: str):
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _manifest("clamp-ste", candidate_curve)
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


def test_twenty_epoch_comparator_rejects_two_sided_seed_drift():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _manifest("clamp-ste", candidate_curve)
    control_manifest["effective_overrides"]["seed"] = 43
    candidate_manifest["effective_overrides"]["seed"] = 43
    with pytest.raises(ValueError, match="optimization override drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_two_sided_forged_source_identity():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    candidate_manifest = _manifest("clamp-ste", candidate_curve)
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


def test_twenty_epoch_comparator_rejects_curve_checkpoint_sha_swap():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    candidate_curve["rows"][4]["checkpoint_sha256"] = candidate_curve["rows"][3]["checkpoint_sha256"]
    with pytest.raises(ValueError, match="curve/checkpoint binding drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            _manifest("clamp-ste", candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_trainer_epoch_record_drift():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    control_manifest["trainer"]["epoch_records"][7]["ema_updates"] += 1
    with pytest.raises(ValueError, match="trainer epoch record 7 drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            _manifest("clamp-ste", candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_extra_checkpoint():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    control_manifest = _manifest("control", control_curve)
    control_manifest["checkpoints"].append(dict(control_manifest["checkpoints"][-1]))
    with pytest.raises(ValueError, match="checkpoint set drift"):
        compare_twenty_epoch_lanes(
            control_manifest,
            control_curve,
            _manifest("clamp-ste", candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_lane_execution_drift():
    control_curve = _curve("control", _rows(1.0, 2.0, epochs=20))
    candidate_curve = _curve("clamp-ste", _rows(0.9, 2.0, epochs=20))
    candidate_manifest = _manifest("clamp-ste", candidate_curve)
    candidate_manifest["lane_contract"]["patched"] = False
    with pytest.raises(ValueError, match="lane execution contract drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            candidate_manifest,
            candidate_curve,
        )


def test_twenty_epoch_comparator_rejects_saturation_denominator_drift():
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_total_count"] = 999
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    with pytest.raises(ValueError, match="denominator drift"):
        compare_twenty_epoch_lanes(
            _manifest("control", control_curve),
            control_curve,
            _manifest("clamp-ste", candidate_curve),
            candidate_curve,
        )


def test_twenty_epoch_comparator_fails_scene_and_saturation_rules():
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
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is False
    assert report["checks"]["true_head_saturation_reduction_ge_90pct"] is False
    assert report["checks"]["both_scene_epe_strictly_improve"] is False
    assert report["checks"]["no_scene_rmse_regression_gt_10pct"] is False
    assert report["selected_candidate"] is None
    assert report["next_lane"] == "metric-loss"


def test_twenty_epoch_comparator_stops_when_control_is_ineligible():
    control_rows = _rows(TWENTY_EPOCH_EPE_MAX_M + 0.01, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    report = compare_twenty_epoch_lanes(
        _manifest("control", control_curve),
        control_curve,
        _manifest("clamp-ste", candidate_curve),
        candidate_curve,
    )
    assert report["passed"] is False
    assert report["checks"]["control_eligibility_passed"] is False
    assert report["selected_candidate"] is None
    assert report["next_lane"] is None
    assert report["stop_reason"]


def test_twenty_epoch_comparison_writer_hashes_inputs_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    control_rows = _rows(1.0, 2.0, epochs=20)
    candidate_rows = _rows(0.9, 2.0, epochs=20)
    candidate_rows[-1]["true_head_ge_5_count"] = 10
    control_curve = _curve("control", control_rows)
    candidate_curve = _curve("clamp-ste", candidate_rows)
    payloads = {
        "control_manifest": _manifest("control", control_curve),
        "control_curve": control_curve,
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
    output = tmp_path / "decision" / "matched20.json"
    report = write_twenty_epoch_comparison(
        paths["control_manifest"],
        paths["control_curve"],
        paths["candidate_manifest"],
        paths["candidate_curve"],
        output,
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
        )


def test_source_code_identity_requires_full_lowercase_commit():
    with pytest.raises(ValueError, match="40-hex"):
        source_code_identity("7478a06")


def test_source_code_identity_rejects_non_head_commit():
    with pytest.raises(ValueError, match="HEAD mismatch"):
        source_code_identity("a" * 40)
