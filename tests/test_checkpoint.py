from pathlib import Path

import pytest
import torch

from tinymonodepth.checkpoint import inspect_checkpoint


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


def _write_checkpoint(path: Path) -> None:
    torch.save(
        {
            "epoch": 7,
            "best_fitness": 0.8,
            "ema": _DepthModel(),
            "train_metrics": {"fitness": 0.75},
            "depth_calibration": {"status": "selected", "candidate": "scale-only"},
            "version": "8.4.130",
        },
        path,
    )


def test_inspect_checkpoint_records_selection_and_calibration(tmp_path: Path):
    checkpoint = tmp_path / "epoch7.pt"
    _write_checkpoint(checkpoint)

    report = inspect_checkpoint(checkpoint)

    assert report["epoch"] == 7
    assert report["fitness"] == pytest.approx(0.75)
    assert report["best_fitness"] == pytest.approx(0.8)
    assert report["cal_a"] == pytest.approx(1.0)
    assert report["cal_b"] == pytest.approx(-0.25)
    assert report["depth_calibration"]["candidate"] == "scale-only"
    assert report["task"] == "depth"
    assert len(report["sha256"]) == 64
