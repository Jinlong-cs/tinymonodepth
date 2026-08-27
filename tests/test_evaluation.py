from pathlib import Path

import numpy as np
import pytest

from tinymonodepth.evaluation import (
    MAX_DEPTH_M,
    DepthPair,
    MetricAccumulator,
    _default_predictor,
    _depth_from_result,
    _safe_prediction,
    evaluate_checkpoints,
    load_depth_pairs,
)
from tinymonodepth.hashing import sha256_file


def _dataset(tmp_path: Path, targets: dict[str, np.ndarray]) -> Path:
    root = tmp_path / "dataset"
    for scene, target in targets.items():
        image = root / "images" / "test" / scene / "frame.jpg"
        depth = root / "depth" / "test" / scene / "frame.npy"
        image.parent.mkdir(parents=True, exist_ok=True)
        depth.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"synthetic image placeholder")
        np.save(depth, target.astype(np.float32), allow_pickle=False)
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {root}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "camera_scope: front-only",
                "nc: 1",
                "names: [depth]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return yaml_path


def test_raw_metrics_penalize_nonfinite_prediction_at_eight_metres():
    target = np.array([1.0, 2.0, 4.0, 6.0], dtype=np.float32)
    prediction = np.array([1.0, np.nan, 2.0, 12.0], dtype=np.float32)
    safe, covered = _safe_prediction(prediction)
    accumulator = MetricAccumulator()
    accumulator.update(safe, target, covered)

    metrics = accumulator.report()["pixel_pooled"]

    assert safe.tolist() == [1.0, MAX_DEPTH_M, 2.0, 12.0]
    assert metrics["epe_m"] == pytest.approx(3.5)
    assert metrics["rmse_m"] == pytest.approx(np.sqrt(19.0))
    assert metrics["abs_rel"] == pytest.approx((0.0 + 3.0 + 0.5 + 1.0) / 4.0)
    assert metrics["signed_bias_m"] == pytest.approx(2.5)
    assert metrics["scale_ratio"] == pytest.approx(23.0 / 13.0)
    assert metrics["coverage"] == pytest.approx(0.75)
    assert metrics["delta1"] == pytest.approx(0.25)
    assert metrics["delta2"] == pytest.approx(0.25)
    assert metrics["delta3"] == pytest.approx(0.25)


def test_raw_metrics_do_not_clip_finite_positive_predictions():
    prediction = np.array([0.1, 12.0], dtype=np.float32)
    safe, covered = _safe_prediction(prediction)

    np.testing.assert_array_equal(safe, prediction)
    assert covered.tolist() == [True, True]


def test_dataset_pairs_images_to_float_npy_and_scene(tmp_path: Path):
    yaml_path = _dataset(tmp_path, {"scene-a": np.ones((2, 3), dtype=np.float32)})

    pairs, metadata = load_depth_pairs(yaml_path)

    assert len(pairs) == 1
    assert pairs[0].scene == "scene-a"
    assert pairs[0].depth == yaml_path.parent / "depth" / "test" / "scene-a" / "frame.npy"
    assert metadata["camera_scope"] == "front-only"


def test_real_ultralytics_results_depth_api_is_used_without_gpu(tmp_path: Path):
    import torch
    from ultralytics.engine.results import Results

    image = (tmp_path / "images" / "test" / "scene-a" / "frame.jpg").resolve()
    image.parent.mkdir(parents=True)
    image.write_bytes(b"placeholder")
    pair = type("Pair", (), {"image": image})()
    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    result = Results(
        orig_img=np.zeros((2, 2, 3), dtype=np.uint8),
        path=str(image),
        names={0: "depth"},
        depth=expected,
    )

    actual = _depth_from_result(result, pair)

    np.testing.assert_array_equal(actual, expected.numpy())


def test_default_predictor_chunks_path_lists_to_honor_batch(monkeypatch, tmp_path: Path):
    import ultralytics

    pairs = []
    for index in range(5):
        image = (tmp_path / f"frame-{index}.jpg").resolve()
        image.write_bytes(b"placeholder")
        pairs.append(DepthPair(image=image, depth=tmp_path / f"frame-{index}.npy", scene="scene-a"))

    calls = []

    class FakeData:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.full((2, 3), self.value, dtype=np.float32)

    class FakeModel:
        task = "depth"

        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def predict(self, *, source, **kwargs):
            calls.append({"source": source, **kwargs})
            return iter(
                type(
                    "Result",
                    (),
                    {"path": path, "depth": type("Depth", (), {"data": FakeData(index)})()},
                )()
                for index, path in enumerate(source)
            )

    monkeypatch.setattr(ultralytics, "YOLO", FakeModel)

    predictions = list(_default_predictor(tmp_path / "epoch0.pt", pairs, (352, 640), "cpu", 2))

    assert [len(call["source"]) for call in calls] == [2, 2, 1]
    assert [path for call in calls for path in call["source"]] == [str(pair.image) for pair in pairs]
    assert all(call["batch"] == 2 and call["stream"] is True for call in calls)
    assert len(predictions) == len(pairs)


def test_epoch_ranking_copies_hash_verified_pixel_pooled_raw_best(tmp_path: Path):
    target = np.array([[1.0, 2.0], [4.0, 6.0]], dtype=np.float32)
    yaml_path = _dataset(tmp_path, {"scene-a": target, "scene-b": target})
    weights = tmp_path / "weights"
    weights.mkdir()
    epoch1 = weights / "epoch1.pt"
    epoch2 = weights / "epoch2.pt"
    epoch1.write_bytes(b"worse epoch")
    epoch2.write_bytes(b"best epoch")
    calls = []

    def predictor(checkpoint, pairs, imgsz, device, batch):
        calls.append((checkpoint.name, imgsz, device, batch))
        offset = 1.0 if checkpoint.name == "epoch1.pt" else 0.0
        return [np.load(pair.depth, allow_pickle=False) + offset for pair in pairs]

    def reader(checkpoint):
        return {"path": str(checkpoint.resolve()), "sha256": sha256_file(checkpoint), "epoch": checkpoint.stem}

    output = tmp_path / "evaluation"
    report = evaluate_checkpoints(
        [weights],
        yaml_path,
        output,
        predictor=predictor,
        checkpoint_reader=reader,
    )

    assert report["protocol"]["alignment"] == "none"
    assert report["protocol"]["inference_imgsz_hw"] == [352, 640]
    assert report["ranking"][0]["checkpoint"] == str(epoch2.resolve())
    assert report["ranking"][0]["raw_epe_m"] == pytest.approx(0.0)
    assert report["raw_best"]["copy_sha256"] == sha256_file(output / "raw_epe_best.pt")
    assert (output / "raw_epe_best.pt").read_bytes() == epoch2.read_bytes()
    assert set(report["checkpoints"][0]["per_scene"]) == {"scene-a", "scene-b"}
    assert set(report["checkpoints"][0]["depth_buckets"]) == {"(0.2,2]m", "(2,5]m", "(5,8]m"}
    assert all(call[1] == (352, 640) for call in calls)


def test_evaluation_refuses_existing_output(tmp_path: Path):
    yaml_path = _dataset(tmp_path, {"scene-a": np.ones((2, 2), dtype=np.float32)})
    checkpoint = tmp_path / "epoch0.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(FileExistsError):
        evaluate_checkpoints(
            [checkpoint],
            yaml_path,
            output,
            predictor=lambda *_args: [],
            checkpoint_reader=lambda path: {"path": str(path), "sha256": sha256_file(path)},
        )
