import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tinymonodepth.hashing import sha256_file
from tinymonodepth.training import TrainingConfig, run_training



class _DepthHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cal_a", torch.tensor([1.0]))
        self.register_buffer("cal_b", torch.tensor([-0.25]))


class _DepthModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = _DepthHead()
        self.task = "depth"
        self.args = {"task": "depth", "imgsz": 768}


def _config(tmp_path: Path) -> TrainingConfig:
    model = tmp_path / "yolo26n-depth.pt"
    model.write_bytes(b"official checkpoint identity")
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        "\n".join(
            [
                f"path: {tmp_path}",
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
    return TrainingConfig(
        model=model,
        data=dataset,
        output_dir=tmp_path / "run",
        device="cpu",
        optimizer="AdamW",
        lr0=1e-4,
        batch=2,
        workers=0,
        dlam=0.0,
    )


class _FakeYOLO:
    task = "depth"

    def __init__(self, _model: str, captured: dict):
        self.captured = captured
        self.trainer = None
        self.model = _DepthModel()

    def train(self, **kwargs):
        self.captured.update(kwargs)
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        weights = save_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "epoch": 99,
            "best_fitness": 0.5,
            "ema": self.model,
            "train_metrics": {"fitness": 0.5},
            "version": "8.4.130",
        }
        for name in ("best.pt", "last.pt", *(f"epoch{epoch}.pt" for epoch in range(100))):
            torch.save(checkpoint, weights / name)
        (save_dir / "results.csv").write_text(
            "epoch,time,train/loss\n" + "".join(f"{epoch},1.0,0.5\n" for epoch in range(1, 101)),
            encoding="utf-8",
        )
        self.trainer = SimpleNamespace(save_dir=save_dir, epoch=99)


class _IncompleteYOLO(_FakeYOLO):
    def train(self, **kwargs):
        self.captured.update(kwargs)
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        weights = save_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        (weights / "best.pt").write_bytes(b"partial")
        (weights / "last.pt").write_bytes(b"partial")
        (weights / "epoch0.pt").write_bytes(b"partial")
        (save_dir / "results.csv").write_text("epoch,time,train/loss\n1,1.0,0.5\n", encoding="utf-8")
        self.trainer = SimpleNamespace(save_dir=save_dir, epoch=0)


def test_training_wrapper_freezes_metric_lane_and_manifest(tmp_path: Path):
    config = _config(tmp_path)
    captured = {}

    manifest = run_training(
        config,
        yolo_factory=lambda model: _FakeYOLO(model, captured),
        environment_reader=lambda: {"test": True},
    )

    assert captured["epochs"] == 100
    assert captured["imgsz"] == 768
    assert captured["save_period"] == 1
    assert captured["seed"] == 42
    assert captured["optimizer"] == "AdamW"
    assert captured["lr0"] == pytest.approx(1e-4)
    assert captured["warmup_bias_lr"] == pytest.approx(1e-4)
    assert captured["dlam"] == 0.0
    assert captured["rect"] is True
    for key in ("degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr", "mosaic"):
        assert captured[key] == 0.0
    assert manifest["status"] == "completed"
    assert manifest["source_checkpoint"]["sha256"] == sha256_file(config.model)
    assert manifest["dataset"]["yaml_sha256"] == sha256_file(config.data)
    assert manifest["selection_contract"]["is_raw_scale_best"] is False
    assert manifest["training_calibration"]["source"]["cal_b"] == pytest.approx(-0.25)
    assert manifest["training_calibration"]["training"] == {"cal_a": 1.0, "cal_b": 0.0}
    stored = json.loads((config.output_dir / "training_manifest.json").read_text(encoding="utf-8"))
    assert stored["effective_train_args"]["batch"] == 2
    assert stored["epoch_checkpoint_count"] == 100
    assert stored["completion"]["results_row_count"] == 100


def test_training_wrapper_refuses_existing_output(tmp_path: Path):
    config = _config(tmp_path)
    config.output_dir.mkdir()

    with pytest.raises(FileExistsError):
        run_training(config, yolo_factory=lambda _model: None, environment_reader=lambda: {})


def test_training_wrapper_rejects_incomplete_epoch_set(tmp_path: Path):
    config = _config(tmp_path)

    with pytest.raises(RuntimeError, match="exactly one checkpoint for each epoch"):
        run_training(
            config,
            yolo_factory=lambda model: _IncompleteYOLO(model, {}),
            environment_reader=lambda: {"test": True},
        )

    manifest = json.loads((config.output_dir / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["training_calibration"]["training"] == {"cal_a": 1.0, "cal_b": 0.0}


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("optimizer", "auto", "optimizer=auto is forbidden"),
        ("optimizer", "SGD", "requires --optimizer AdamW"),
        ("lr0", 1e-3, "requires --lr0"),
        ("dlam", 1.0, "requires --dlam 0"),
    ],
)
def test_training_wrapper_rejects_non_frozen_lane(tmp_path: Path, field: str, value, match: str):
    config = _config(tmp_path)
    values = config.__dict__.copy()
    values[field] = value

    with pytest.raises(ValueError, match=match):
        run_training(TrainingConfig(**values), yolo_factory=lambda _model: None, environment_reader=lambda: {})
