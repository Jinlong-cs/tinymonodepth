import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from tinymonodepth.diagnostics import (
    DIAGNOSTIC_SEED,
    DeterministicBoundedSample,
    DiagnosticPrediction,
    InputGeometry,
    STAGE_A_DATA_YAML_SHA256,
    _stage_a_subset_contract,
    apply_log_affine,
    border_ring_masks,
    deterministic_stratified_subset,
    direct_tensor_predictor,
    fit_log_affine,
    load_diagnostic_log_affine_from,
    prepare_surface_image,
    resolve_surface,
    run_diagnostics,
)
from tinymonodepth.evaluation import DepthPair
from tinymonodepth.hashing import sha256_file


def test_three_frozen_surfaces_have_explicit_shapes(tmp_path: Path):
    image = np.zeros((352, 640, 3), dtype=np.uint8)
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image)

    native, native_geometry = prepare_surface_image(path, resolve_surface("native"))
    rect, rect_geometry = prepare_surface_image(path, resolve_surface("rect-letterbox"))
    square, square_geometry = prepare_surface_image(path, resolve_surface("scale-fill"))

    assert native.shape == (3, 352, 640)
    assert native_geometry.input_hw == (352, 640)
    assert rect.shape == (3, 448, 768)
    assert rect_geometry.input_hw == (448, 768)
    assert rect_geometry.resized_hw == (422, 768)
    assert rect_geometry.pad_tblr == (13, 13, 0, 0)
    assert square.shape == (3, 768, 768)
    assert square_geometry.pad_tblr == (0, 0, 0, 0)

    wrong_native = tmp_path / "wrong-native.png"
    assert cv2.imwrite(str(wrong_native), np.zeros((353, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="refuses implicit resize"):
        prepare_surface_image(wrong_native, resolve_surface("native"))


def test_scale_only_log_fit_recovers_multiplier_and_rejects_slope_change():
    prediction = np.array([0.5, 1.0, 2.0, np.nan], dtype=np.float32)
    target = np.array([1.0, 2.0, 4.0, 3.0], dtype=np.float32)

    fit = fit_log_affine(prediction, target)
    calibrated = apply_log_affine(prediction, a=fit["a"], b=fit["b"])

    assert fit["a"] == 1.0
    assert fit["multiplicative_scale"] == pytest.approx(2.0)
    np.testing.assert_allclose(calibrated[:3], target[:3], rtol=1e-6)
    assert np.isnan(calibrated[3])
    with pytest.raises(ValueError, match="a=1"):
        apply_log_affine(prediction, a=0.9, b=0.0)


def test_bounded_quantile_sample_is_deterministic_and_capacity_bounded():
    first = DeterministicBoundedSample(capacity=32, seed=17)
    second = DeterministicBoundedSample(capacity=32, seed=17)
    for chunk in np.array_split(np.arange(1000, dtype=np.float32), 10):
        first.update(chunk)
        second.update(chunk)

    assert first.seen == 1000
    assert first.report()["sample_count"] == 32
    assert first.report() == second.report()


def test_external_calibration_loader_requires_matching_train256_provenance(tmp_path: Path):
    checkpoint = tmp_path / "official.pt"
    checkpoint.write_bytes(b"checkpoint")
    source = {
        "checkpoint": {"sha256": sha256_file(checkpoint)},
        "dataset": {"split": "train", "yaml_sha256": "dataset-sha"},
        "surface": {"name": "native"},
        "protocol": {"calibration_mode": "stored"},
        "subset": {"selected_count": 256, "seed": DIAGNOSTIC_SEED},
        "diagnostics": {
            "raw_primary": {"image_count": 256},
            "scale_only_log_calibration_fit": {"fit": {"a": 1.0, "b": 0.25}},
        },
        "per_scene": {"train-a": {}, "train-b": {}, "train-c": {}},
    }
    source_path = tmp_path / "train-diagnostics.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")

    calibration, provenance = load_diagnostic_log_affine_from(
        source_path,
        checkpoint=checkpoint,
        surface_name="native",
        calibration_mode="stored",
    )

    assert calibration == (1.0, 0.25)
    assert provenance["source_scenes"] == ["train-a", "train-b", "train-c"]
    assert provenance["sha256"] == sha256_file(source_path)
    source["surface"]["name"] = "scale-fill"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="surface"):
        load_diagnostic_log_affine_from(
            source_path,
            checkpoint=checkpoint,
            surface_name="native",
            calibration_mode="stored",
        )


def test_border_rings_are_disjoint_and_cover_every_pixel():
    masks = border_ring_masks(80, 100)
    stacked = np.stack(list(masks.values())).astype(np.int32)

    assert np.all(stacked.sum(axis=0) == 1)
    assert masks["0_to_4_px"].sum() > 0
    assert masks["interior_ge_32_px"].sum() > 0


def test_stratified_train256_is_deterministic_and_largest_remainder(tmp_path: Path):
    counts = {"scene-a": 1188, "scene-b": 1193, "scene-c": 522}
    pairs = [
        DepthPair(
            image=tmp_path / "images" / "train" / scene / f"{index:04d}.jpg",
            depth=tmp_path / "depth" / "train" / scene / f"{index:04d}.npy",
            scene=scene,
        )
        for scene, count in counts.items()
        for index in range(count)
    ]

    first, first_manifest = deterministic_stratified_subset(pairs, 256, DIAGNOSTIC_SEED)
    second, second_manifest = deterministic_stratified_subset(pairs, 256, DIAGNOSTIC_SEED)

    assert [pair.image for pair in first] == [pair.image for pair in second]
    assert first_manifest["selection_sha256"] == second_manifest["selection_sha256"]
    assert first_manifest["selected_scene_counts"] == {"scene-a": 105, "scene-b": 105, "scene-c": 46}


def _dataset(tmp_path: Path) -> tuple[Path, list[DepthPair]]:
    root = tmp_path / "dataset"
    pairs = []
    for scene, value in (("unseen-a", 2.0), ("unseen-b", 4.0)):
        image = root / "images" / "val" / scene / "frame.jpg"
        depth = root / "depth" / "val" / scene / "frame.npy"
        image.parent.mkdir(parents=True, exist_ok=True)
        depth.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"injected predictor does not decode this")
        np.save(depth, np.full((80, 100), value, dtype=np.float32), allow_pickle=False)
        pairs.append(DepthPair(image=image.resolve(), depth=depth.resolve(), scene=scene))
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(
            (
                f"path: {root}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "camera_scope: front-only",
                "nc: 1",
                "names: [depth]",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return yaml_path, pairs


def test_single_run_writes_raw_tail_saturation_border_json_and_csv(tmp_path: Path):
    yaml_path, _pairs = _dataset(tmp_path)
    checkpoint = tmp_path / "epoch0.pt"
    checkpoint.write_bytes(b"fake checkpoint")
    geometry = InputGeometry((80, 100), (352, 640), (352, 640), (0, 0, 0, 0))

    def predictor(_checkpoint, pairs, surface, calibration_mode, device, batch):
        assert surface.name == "native"
        assert calibration_mode == "identity"
        assert device == "cpu"
        assert batch == 2
        for index, pair in enumerate(pairs):
            target = np.load(pair.depth, allow_pickle=False)
            prediction = target.copy()
            prediction[:, :4] = 120.0
            raw = np.zeros_like(target)
            raw[:, :4] = 5.5
            head = np.array([[-5.0, 0.0, 5.0, 6.0]], dtype=np.float32)
            yield DiagnosticPrediction(prediction, raw, head, geometry)

    def reader(path):
        return {"path": str(path), "sha256": sha256_file(path), "cal_a": 1.0, "cal_b": 0.0}

    output = tmp_path / "output"
    report = run_diagnostics(
        checkpoint,
        yaml_path,
        output,
        split="val",
        surface_name="native",
        calibration_mode="identity",
        device="cpu",
        batch=2,
        quantile_capacity=128,
        predictor=predictor,
        checkpoint_reader=reader,
    )

    diagnostics = report["diagnostics"]
    assert diagnostics["raw_primary"]["pixel_pooled"]["epe_m"] > 0
    assert diagnostics["prediction_distribution"]["tail_fractions"]["gt_100m"] == pytest.approx(0.04)
    head = diagnostics["raw_logit_saturation"]["true_head_grid"]
    assert head["le_neg4_fraction"] == pytest.approx(0.25)
    assert head["ge_5_fraction"] == pytest.approx(0.5)
    assert head["decoded_exp5_proxy_fraction"] == pytest.approx(0.5)
    border = diagnostics["border_error"]
    assert border["disjoint"]["0_to_4_px"]["sse_contribution"] == pytest.approx(1.0)
    assert border["cumulative"]["within_4_px"]["sse_contribution"] == pytest.approx(1.0)
    assert set(report["per_scene"]) == {"unseen-a", "unseen-b"}
    assert set(diagnostics["depth_buckets"]) == {"(0.2,2]m", "(2,5]m", "(5,8]m"}
    assert diagnostics["depth_buckets"]["(2,5]m"]["raw_primary"]["pixel_count"] > 0
    assert sum(
        bucket["raw_primary"]["pixel_count"] for bucket in diagnostics["depth_buckets"].values()
    ) == diagnostics["raw_primary"]["pixel_count"]
    assert (output / "diagnostics.json").is_file()
    assert (output / "summary.csv").is_file()


def test_frozen_stage_a_cli_contract_requires_train256_and_full_val():
    assert _stage_a_subset_contract("train", True) == (256, DIAGNOSTIC_SEED)
    assert _stage_a_subset_contract("val", False) == (None, DIAGNOSTIC_SEED)
    with pytest.raises(ValueError, match="requires --train256"):
        _stage_a_subset_contract("train", False)
    with pytest.raises(ValueError, match="forbidden"):
        _stage_a_subset_contract("val", True)


def test_run_rejects_frozen_dataset_hash_before_prediction(tmp_path: Path):
    yaml_path, _pairs = _dataset(tmp_path)
    checkpoint = tmp_path / "official.pt"
    checkpoint.write_bytes(b"fake checkpoint")

    with pytest.raises(ValueError, match="dataset YAML mismatch"):
        run_diagnostics(
            checkpoint,
            yaml_path,
            tmp_path / "must-not-exist",
            split="val",
            surface_name="native",
            calibration_mode="identity",
            device="cpu",
            batch=1,
            expected_data_yaml_sha256=STAGE_A_DATA_YAML_SHA256,
            expected_source_count=768,
            predictor=lambda *_args: (),
            checkpoint_reader=lambda path: {"path": str(path), "sha256": sha256_file(path)},
        )
    assert not (tmp_path / "must-not-exist").exists()


def test_direct_predictor_always_removes_raw_hook(monkeypatch, tmp_path: Path):
    import torch
    import ultralytics
    from ultralytics.nn.modules.head import Depth

    image = np.zeros((352, 640, 3), dtype=np.uint8)
    image_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(image_path), image)
    pair = DepthPair(image_path.resolve(), tmp_path / "unused.npy", "scene")
    head = Depth(c_mid=8, ch=(4, 4, 4))

    class FakeModel(torch.nn.Module):
        stride = torch.tensor([8.0, 16.0, 32.0])

        def __init__(self):
            super().__init__()
            self.depth_head = head

        def fuse(self, verbose=False):
            assert verbose is False
            return self

        def forward(self, inputs):
            batch, _, height, width = inputs.shape
            features = [
                torch.zeros((batch, 4, height // stride, width // stride), device=inputs.device)
                for stride in (8, 16, 32)
            ]
            return self.depth_head(features)

    fake_model = FakeModel()

    class FakeYOLO:
        task = "depth"
        model = fake_model

        def __init__(self, _checkpoint):
            pass

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"fake")

    predictions = list(
        direct_tensor_predictor(
            checkpoint,
            [pair],
            resolve_surface("native"),
            "identity",
            "cpu",
            1,
        )
    )

    assert len(predictions) == 1
    assert not head.head[-1]._forward_hooks


@pytest.mark.parametrize("calibration_mode", ("stored", "identity"))
def test_official_native_direct_path_matches_results_api_when_checkpoint_is_provided(
    calibration_mode: str, tmp_path: Path
):
    """Opt-in parity smoke used in Stage A with TINYMONODEPTH_OFFICIAL_PT."""
    checkpoint_value = os.environ.get("TINYMONODEPTH_OFFICIAL_PT")
    if not checkpoint_value:
        pytest.skip("set TINYMONODEPTH_OFFICIAL_PT to run official-weight parity")
    checkpoint = Path(checkpoint_value).resolve()
    if not checkpoint.is_file():
        pytest.fail(f"TINYMONODEPTH_OFFICIAL_PT does not exist: {checkpoint}")

    from ultralytics import YOLO
    import torch

    generator = np.random.default_rng(7)
    image = generator.integers(0, 256, size=(352, 640, 3), dtype=np.uint8)
    image_path = tmp_path / "synthetic.png"
    assert cv2.imwrite(str(image_path), image)
    pair = DepthPair(image_path.resolve(), tmp_path / "unused.npy", "synthetic")

    direct_results = list(
        direct_tensor_predictor(
            checkpoint,
            [pair],
            resolve_surface("native"),
            calibration_mode,
            "cpu",
            1,
        )
    )
    assert len(direct_results) == 1
    direct = direct_results[0]
    reference_model = YOLO(str(checkpoint))
    if calibration_mode == "identity":
        heads = [
            module
            for module in reference_model.model.modules()
            if hasattr(module, "cal_a") and hasattr(module, "cal_b")
        ]
        assert len(heads) == 1
        with torch.no_grad():
            heads[0].cal_a.fill_(1.0)
            heads[0].cal_b.zero_()
    result = reference_model.predict(
        source=str(image_path),
        imgsz=[352, 640],
        device="cpu",
        verbose=False,
        save=False,
    )[0]
    reference = result.depth.data.detach().float().cpu().numpy()

    np.testing.assert_allclose(direct.depth_m, reference, rtol=2e-5, atol=2e-5)


def test_run_can_apply_train_fitted_scale_as_diagnostic_only(tmp_path: Path):
    yaml_path, _pairs = _dataset(tmp_path)
    checkpoint = tmp_path / "official.pt"
    checkpoint.write_bytes(b"fake checkpoint")
    geometry = InputGeometry((80, 100), (352, 640), (352, 640), (0, 0, 0, 0))

    def predictor(_checkpoint, pairs, *_args):
        for pair in pairs:
            target = np.load(pair.depth, allow_pickle=False)
            yield DiagnosticPrediction(target / 2.0, np.zeros_like(target), np.zeros((2, 2)), geometry)

    report = run_diagnostics(
        checkpoint,
        yaml_path,
        tmp_path / "scaled",
        split="val",
        surface_name="native",
        calibration_mode="stored",
        device="cpu",
        batch=1,
        diagnostic_log_affine=(1.0, math.log(2.0)),
        predictor=predictor,
        checkpoint_reader=lambda path: {"path": str(path), "sha256": sha256_file(path)},
    )

    assert report["diagnostics"]["raw_primary"]["pixel_pooled"]["epe_m"] > 0
    external = report["diagnostics"]["diagnostic_external_scale_only_calibration"]
    assert external["metrics"]["pixel_pooled"]["epe_m"] == pytest.approx(0.0)
