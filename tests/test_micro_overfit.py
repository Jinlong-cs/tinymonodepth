import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import tinymonodepth.micro_overfit as micro
from tinymonodepth.evaluation import DepthPair
from tinymonodepth.hashing import sha256_file
from tinymonodepth.micro_overfit import (
    NATIVE_HW,
    SCENE_QUOTAS,
    SNAPSHOT_STEPS,
    DepthTrainer,
    NativeDepthDataset,
    NativeDepthTrainer,
    PrepareConfig,
    RunConfig,
    _membership_sha256,
    _native_dataset,
    audit_native_loaders,
    build_symlink_mini_view,
    evaluate_gate,
    parse_frame_identity,
    temporal_stratified_subset,
    training_overrides,
    verify_prepared_output,
)


def _write_pair(root: Path, scene: str, index: int, *, native: bool = False) -> DepthPair:
    timestamp = 1_700_000_000_000_000_000 + index * 10
    image = root / "images" / "train" / scene / f"{index}_{timestamp}.jpg"
    depth = root / "depth" / "train" / scene / f"{index}_{timestamp}.npy"
    image.parent.mkdir(parents=True, exist_ok=True)
    depth.parent.mkdir(parents=True, exist_ok=True)
    if native:
        assert cv2.imwrite(str(image), np.zeros((*NATIVE_HW, 3), dtype=np.uint8))
        np.save(depth, np.full(NATIVE_HW, 2.0, dtype=np.float32), allow_pickle=False)
    else:
        image.write_bytes(f"image-{scene}-{index}".encode())
        depth.write_bytes(f"depth-{scene}-{index}".encode())
    return DepthPair(image.resolve(), depth.resolve(), scene)


def test_temporal_subset_uses_exact_scene_quotas_and_midpoint_bins(tmp_path: Path):
    pairs = [*(_write_pair(tmp_path, "a", index) for index in range(8))]
    pairs += [_write_pair(tmp_path, "b", index) for index in range(5)]

    first, manifest = temporal_stratified_subset(
        list(reversed(pairs)),
        {"a": 3, "b": 2},
        expected_scene_counts={"a": 8, "b": 5},
    )
    second, repeated = temporal_stratified_subset(
        pairs,
        {"a": 3, "b": 2},
        expected_scene_counts={"a": 8, "b": 5},
    )

    assert [pair.image for pair in first] == [pair.image for pair in second]
    assert manifest["selection_sha256"] == repeated["selection_sha256"]
    assert manifest["selected_scene_counts"] == {"a": 3, "b": 2}
    assert [entry["source_rank_range"] for entry in manifest["scenes"]["a"]["bins"]] == [
        [0, 2],
        [2, 5],
        [5, 8],
    ]
    assert [entry["selected_source_rank"] for entry in manifest["scenes"]["a"]["bins"]] == [1, 4, 6]
    with pytest.raises(ValueError, match="source scene counts changed"):
        temporal_stratified_subset(pairs, {"a": 3, "b": 2}, expected_scene_counts={"a": 7, "b": 6})


def test_frame_identity_rejects_non_frozen_filename():
    assert parse_frame_identity("12_1700000000000000000.jpg") == (12, 1_700_000_000_000_000_000)
    with pytest.raises(ValueError, match="<frame_index>_<timestamp_ns>"):
        parse_frame_identity("frame-12.jpg")


def test_temporal_subset_rejects_image_depth_identity_mismatch(tmp_path: Path):
    pair = _write_pair(tmp_path, "a", 0)
    mismatched = DepthPair(pair.image, pair.depth.with_name("1_1700000000000000001.npy"), pair.scene)

    with pytest.raises(ValueError, match="image/depth stem mismatch"):
        temporal_stratified_subset([mismatched], {"a": 1})


def _write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fake_frozen_preparation(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "prepared"
    selected = []
    offset = 0
    for scene, quota in SCENE_QUOTAS.items():
        selected.extend(
            _write_pair(tmp_path / "source", scene, offset + index, native=True)
            for index in range(quota)
        )
        offset += quota
    view = build_symlink_mini_view(selected, root / "mini_view")
    preparation = root / "preparation"
    subset = {
        "schema_version": 1,
        "selected_count": 64,
        "selected_scene_counts": SCENE_QUOTAS,
        "source_data_yaml_sha256": micro.SOURCE_DATA_YAML_SHA256,
        "selection_sha256": "selection",
        "scenes": {
            scene: {
                "bins": [
                    {
                        "source_image": entry["source_image"],
                        "source_depth": entry["source_depth"],
                    }
                    for entry in view["entries"]
                    if entry["split"] == "train" and entry["scene"] == scene
                ]
            }
            for scene in SCENE_QUOTAS
        },
    }
    subset_path = preparation / "subset_manifest.json"
    view_path = preparation / "mini_view_manifest.json"
    audit_path = preparation / "loader_audit.json"
    _write_manifest(subset_path, subset)
    _write_manifest(view_path, view)
    membership = sorted(
        (entry["source_image"], entry["source_depth"])
        for entry in view["entries"]
        if entry["split"] == "train"
    )
    _write_manifest(audit_path, {"membership_sha256": _membership_sha256(membership), "splits": {}})
    _write_manifest(
        preparation / "preparation_manifest.json",
        {
            "status": "completed",
            "artifacts": {
                "subset_manifest_sha256": sha256_file(subset_path),
                "mini_view_manifest_sha256": sha256_file(view_path),
                "loader_audit_sha256": sha256_file(audit_path),
            },
        },
    )
    return root, selected[0].image


def test_prepared_view_rechecks_symlink_targets_and_source_hashes(tmp_path: Path):
    root, source_image = _fake_frozen_preparation(tmp_path)

    report = verify_prepared_output(root, rerun_loader_audit=False)

    assert report["membership_sha256"]
    assert report["selection_sha256"] == "selection"
    source_image.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="source content hash drift"):
        verify_prepared_output(root, rerun_loader_audit=False)


def test_prepared_view_rejects_subset_and_view_membership_mismatch(tmp_path: Path):
    root, _source_image = _fake_frozen_preparation(tmp_path)
    preparation = root / "preparation"
    subset_path = preparation / "subset_manifest.json"
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    first_scene = next(iter(subset["scenes"].values()))
    first_scene["bins"][0]["source_image"] = first_scene["bins"][1]["source_image"]
    _write_manifest(subset_path, subset)
    manifest_path = preparation / "preparation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["subset_manifest_sha256"] = sha256_file(subset_path)
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="subset manifest is not 64 unique|subset and mini-view memberships differ"):
        verify_prepared_output(root, rerun_loader_audit=False)


def _native_data(root: Path, count: int, *, height: int = NATIVE_HW[0]) -> list[DepthPair]:
    pairs = []
    for index in range(count):
        scene = "scene"
        timestamp = 1_700_000_000_000_000_000 + index
        image = root / "images" / "train" / scene / f"{index}_{timestamp}.jpg"
        depth = root / "depth" / "train" / scene / f"{index}_{timestamp}.npy"
        image.parent.mkdir(parents=True, exist_ok=True)
        depth.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(image), np.zeros((height, NATIVE_HW[1], 3), dtype=np.uint8))
        np.save(depth, np.full((height, NATIVE_HW[1]), 2.0, dtype=np.float32), allow_pickle=False)
        pairs.append(DepthPair(image.resolve(), depth.resolve(), scene))
    return pairs


def test_native_dataset_emits_exact_image_and_depth_shape_and_rejects_resize(tmp_path: Path):
    root = tmp_path / "native"
    _native_data(root, 1)
    data = {"names": ["depth"], "nc": 1, "depth_scale": 1.0, "channels": 3}
    dataset = _native_dataset(
        img_path=root / "images" / "train",
        data=data,
        cache_path=tmp_path / "cache" / "native.cache",
    )

    sample = dataset[0]

    assert isinstance(dataset, NativeDepthDataset)
    assert dataset.augment is False
    assert dataset.rect is False
    assert sample["img"].shape == (3, *NATIVE_HW)
    assert sample["depth"].shape == (1, *NATIVE_HW)
    assert (tmp_path / "cache" / "native.cache").is_file()

    wrong = tmp_path / "wrong"
    _native_data(wrong, 1, height=NATIVE_HW[0] + 1)
    wrong_dataset = _native_dataset(
        img_path=wrong / "images" / "train",
        data=data,
        cache_path=tmp_path / "cache" / "wrong.cache",
    )
    with pytest.raises(ValueError, match=r"refuses (?:image|depth) resize"):
        wrong_dataset[0]


def test_loader_audit_proves_train_val_membership_and_batch_shapes(tmp_path: Path):
    selected = _native_data(tmp_path / "source", 8)
    view = build_symlink_mini_view(selected, tmp_path / "mini")

    audit = audit_native_loaders(view["data_yaml"], tmp_path / "cache", expected_count=8)

    assert audit["membership_identical"] is True
    assert audit["splits"]["train"]["augment"] is False
    assert audit["splits"]["val"]["augment"] is False
    assert audit["splits"]["train"]["batch_image_shape"] == [8, 3, *NATIVE_HW]
    assert audit["splits"]["val"]["batch_depth_shape"] == [8, 1, *NATIVE_HW]
    assert audit["splits"]["train"]["batch_count"] == 1
    assert audit["splits"]["val"]["drop_last"] is False


def test_frozen_training_overrides_are_native_exact_and_nonaugmenting(tmp_path: Path):
    overrides = training_overrides(
        RunConfig(tmp_path / "official.pt", tmp_path / "run", "0"),
        tmp_path / "data.yaml",
    )

    assert overrides["epochs"] == 250
    assert overrides["batch"] == overrides["nbs"] == 8
    assert overrides["imgsz"] == 640
    assert overrides["workers"] == 0
    assert overrides["optimizer"] == "AdamW"
    assert overrides["lr0"] == pytest.approx(1e-4)
    assert overrides["weight_decay"] == 0.0
    assert overrides["lrf"] == 1.0
    assert overrides["warmup_epochs"] == 0.0
    assert overrides["dlog"] == 1.0
    assert overrides["dgrad"] == 0.5
    assert overrides["dlam"] == 0.0
    assert overrides["amp"] is False
    assert overrides["compile"] is False
    assert overrides["time"] is None
    assert overrides["save_period"] == -1
    assert overrides["val"] is False
    assert overrides["rect"] is False
    assert overrides["cache"] is False
    assert overrides["augment"] is False
    assert overrides["augmentations"] == []
    for key in (
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "bgr",
        "mosaic",
        "mixup",
        "cutmix",
        "copy_paste",
        "multi_scale",
        "close_mosaic",
    ):
        assert overrides[key] == 0
    with pytest.raises(ValueError, match="forbids multi-device"):
        training_overrides(RunConfig(tmp_path / "m.pt", tmp_path / "run", "0,1"), tmp_path / "d.yaml")


def test_second_pipeline_build_is_fatal_before_oom_rebuild():
    trainer = object.__new__(NativeDepthTrainer)
    trainer._pipeline_build_count = 1

    with pytest.raises(RuntimeError, match="OOM auto-batch recovery"):
        trainer._build_train_pipeline()


def test_nan_recovery_is_fatal_and_finite_state_never_requests_recovery():
    trainer = object.__new__(NativeDepthTrainer)
    trainer.loss = torch.tensor(float("nan"))
    trainer.fitness = 1.0
    with pytest.raises(RuntimeError, match="automatic checkpoint recovery is forbidden"):
        trainer._handle_nan_recovery(2)
    trainer.loss = torch.tensor(1.0)
    trainer.fitness = 0.5
    assert trainer._handle_nan_recovery(2) is False


def test_optimizer_counter_and_ema_must_advance_exactly_once(monkeypatch):
    def fake_optimizer_step(trainer):
        trainer.ema.updates += 1

    monkeypatch.setattr(DepthTrainer, "optimizer_step", fake_optimizer_step)
    trainer = object.__new__(NativeDepthTrainer)
    trainer.ema = SimpleNamespace(updates=0)
    trainer.optimizer_update_count = 0
    trainer.loss = torch.tensor(1.0)

    trainer.optimizer_step()

    assert trainer.optimizer_update_count == 1
    assert trainer.ema.updates == 1
    trainer.ema.updates = 3
    with pytest.raises(RuntimeError, match="counter drift before update"):
        trainer.optimizer_step()


def test_optimizer_step_rejects_nonfinite_loss_before_update(monkeypatch):
    called = False

    def fake_optimizer_step(_trainer):
        nonlocal called
        called = True

    monkeypatch.setattr(DepthTrainer, "optimizer_step", fake_optimizer_step)
    trainer = object.__new__(NativeDepthTrainer)
    trainer.loss = torch.tensor(float("nan"))
    trainer.ema = SimpleNamespace(updates=0)
    trainer.optimizer_update_count = 0

    with pytest.raises(RuntimeError, match="before optimizer update"):
        trainer.optimizer_step()
    assert called is False


def test_exact_200_step_snapshot_is_copied_only_after_matching_epoch(monkeypatch, tmp_path: Path):
    def fake_save_model(trainer):
        trainer.last.write_bytes(b"checkpoint")
        return True

    monkeypatch.setattr(DepthTrainer, "save_model", fake_save_model)
    trainer = object.__new__(NativeDepthTrainer)
    trainer.epoch = 24
    trainer.optimizer_update_count = 200
    trainer.ema = SimpleNamespace(updates=200)
    trainer.snapshot_dir = tmp_path / "snapshots"
    trainer.snapshot_dir.mkdir()
    (trainer.snapshot_dir / "step0000.pt").write_bytes(b"step0")
    trainer.last = tmp_path / "last.pt"
    trainer.snapshot_records = []

    assert trainer.save_model() is True

    assert (trainer.snapshot_dir / "step0200.pt").read_bytes() == b"checkpoint"
    assert trainer.snapshot_records[0]["step"] == 200
    assert trainer.snapshot_records[0]["epoch_zero_based"] == 24
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        trainer.save_model()
    trainer.epoch = 25
    trainer.optimizer_update_count = 200
    with pytest.raises(RuntimeError, match="epoch/update identity drift"):
        trainer.save_model()


def test_final_eval_uses_detection_path_and_never_depth_auto_calibration(monkeypatch):
    calls = []
    monkeypatch.setattr(NativeDepthTrainer, "_assert_exact_completion", lambda _self: calls.append("assert"))
    monkeypatch.setattr(micro.DetectionTrainer, "final_eval", lambda _self: calls.append("detect-final"))
    monkeypatch.setattr(DepthTrainer, "final_eval", lambda _self: calls.append("depth-final"))
    trainer = object.__new__(NativeDepthTrainer)

    trainer.final_eval()

    assert calls == ["assert", "detect-final", "assert"]


def _passing_curve() -> list[dict]:
    rows = []
    for step in (0, *SNAPSHOT_STEPS):
        rows.append(
            {
                "step": step,
                "epe_m": 1.0 if step < 2000 else 0.09,
                "scale_ratio": 1.0,
                "pred_gt_8m_fraction": 0.0,
                "coverage": 1.0,
                "invalid_nonfinite_count": 0,
                "invalid_nonpositive_count": 0,
                "true_head_total_count": 100,
                "true_head_finite_count": 100,
                "true_head_ge_5_count": {1600: 3, 1800: 2, 2000: 1}.get(step, 5),
            }
        )
    return rows


def test_stage_b_gate_passes_only_when_every_final_and_trend_condition_passes():
    gate = evaluate_gate(_passing_curve())

    assert gate["passed"] is True
    assert all(gate["checks"].values())
    assert [entry["true_head_ge_5_count"] for entry in gate["saturation_trend"]] == [3, 2, 1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epe_m", 0.100001),
        ("scale_ratio", 1.020001),
        ("pred_gt_8m_fraction", 0.001),
        ("coverage", 0.999999),
    ],
)
def test_stage_b_gate_rejects_each_failed_final_threshold(field: str, value: float):
    rows = _passing_curve()
    rows[-1][field] = value

    assert evaluate_gate(rows)["passed"] is False


def test_stage_b_gate_rejects_rising_true_head_saturation():
    rows = _passing_curve()
    for row in rows:
        if row["step"] == 1800:
            row["true_head_ge_5_count"] = 4

    gate = evaluate_gate(rows)

    assert gate["passed"] is False
    assert gate["checks"]["true_head_ge_5_non_increasing_1600_1800_2000"] is False


def test_stage_b_gate_rejects_nonfinite_metrics_and_incomparable_saturation_grid():
    rows = _passing_curve()
    rows[-1]["coverage"] = float("nan")
    with pytest.raises(ValueError, match="non-finite coverage"):
        evaluate_gate(rows)

    rows = _passing_curve()
    next(row for row in rows if row["step"] == 1800)["true_head_total_count"] = 99
    with pytest.raises(ValueError, match="denominators differ"):
        evaluate_gate(rows)


@pytest.mark.parametrize("field", ["invalid_nonfinite_count", "invalid_nonpositive_count"])
def test_stage_b_gate_explicitly_rejects_invalid_predictions(field: str):
    rows = _passing_curve()
    rows[-1][field] = 1

    gate = evaluate_gate(rows)

    assert gate["passed"] is False
    assert gate["checks"][f"{field}_zero"] is False


def test_cli_prepare_and_run_modes_are_separate(monkeypatch, tmp_path: Path, capsys):
    captured = []
    monkeypatch.setattr(
        micro,
        "prepare_micro_overfit",
        lambda config: captured.append(("prepare", config)) or {"status": "completed"},
    )
    monkeypatch.setattr(
        micro,
        "run_micro_overfit",
        lambda config: captured.append(("run", config)) or {"status": "completed", "gate": {"passed": True}},
    )

    micro.main(["--mode", "prepare", "--data", str(tmp_path / "data.yaml"), "--output-dir", str(tmp_path / "p")])
    micro.main(
        [
            "--mode",
            "run",
            "--model",
            str(tmp_path / "official.pt"),
            "--device",
            "0",
            "--output-dir",
            str(tmp_path / "p"),
        ]
    )

    assert isinstance(captured[0][1], PrepareConfig)
    assert isinstance(captured[1][1], RunConfig)
    assert '"status": "completed"' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        micro.main(["--mode", "prepare", "--output-dir", str(tmp_path / "missing")])
