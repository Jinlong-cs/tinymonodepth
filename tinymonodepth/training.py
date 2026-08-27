from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from .checkpoint import inspect_checkpoint
from .hashing import sha256_file

TRAIN_EPOCHS = 100
TRAIN_IMGSZ = 768
TRAIN_SAVE_PERIOD = 1
TRAIN_SEED = 42
TRAIN_OPTIMIZER = "AdamW"
TRAIN_LR0 = 1e-4
TRAIN_DLAM = 0.0
_EPOCH_CHECKPOINT_RE = re.compile(r"epoch(\d+)\.pt")


@dataclass(frozen=True)
class TrainingConfig:
    model: Path
    data: Path
    output_dir: Path
    device: str
    optimizer: str
    lr0: float
    batch: int
    workers: int
    dlam: float


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _git_state() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
            ).stdout.strip()
        )
        return {"root": str(root), "commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"root": str(root), "commit": None, "dirty": None}


def _environment() -> dict[str, Any]:
    import torch
    import ultralytics

    cuda_available = bool(torch.cuda.is_available())
    devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())] if cuda_available else []
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": devices,
        "ultralytics_version": ultralytics.__version__,
        "repository": _git_state(),
    }


def _validate_data_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid dataset YAML {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"dataset YAML root must be a mapping: {path}")
    missing = [key for key in ("train", "val") if not data.get(key)]
    if missing:
        raise ValueError(f"dataset YAML must define non-empty train and val splits: missing {missing}")
    if data.get("names") is None and data.get("nc") is None:
        raise ValueError("dataset YAML must define names or nc")
    if data.get("camera_scope") != "front-only":
        raise ValueError("dataset YAML must declare camera_scope: front-only for this frozen lane")
    return data


def _train_overrides(config: TrainingConfig) -> dict[str, Any]:
    if config.optimizer.lower() == "auto":
        raise ValueError("--optimizer must be explicit; optimizer=auto is forbidden")
    if config.optimizer != TRAIN_OPTIMIZER:
        raise ValueError(f"the frozen main lane requires --optimizer {TRAIN_OPTIMIZER}")
    if config.lr0 <= 0:
        raise ValueError("--lr0 must be positive")
    if config.lr0 != TRAIN_LR0:
        raise ValueError(f"the frozen main lane requires --lr0 {TRAIN_LR0:g}")
    if config.batch <= 0:
        raise ValueError("--batch must be a positive integer")
    if config.workers < 0:
        raise ValueError("--workers must be non-negative")
    if not 0.0 <= config.dlam <= 1.0:
        raise ValueError("--dlam must be in [0, 1]")
    if config.dlam != TRAIN_DLAM:
        raise ValueError(f"the frozen metric-scale lane requires --dlam {TRAIN_DLAM:g}")
    return {
        "data": str(config.data),
        "epochs": TRAIN_EPOCHS,
        "imgsz": TRAIN_IMGSZ,
        "save": True,
        "save_period": TRAIN_SAVE_PERIOD,
        "seed": TRAIN_SEED,
        "deterministic": True,
        "device": config.device,
        "optimizer": config.optimizer,
        "lr0": config.lr0,
        "warmup_bias_lr": config.lr0,
        "batch": config.batch,
        "workers": config.workers,
        "dlam": config.dlam,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "multi_scale": 0.0,
        "close_mosaic": 0,
        "rect": True,
        "project": str(config.output_dir.parent),
        "name": config.output_dir.name,
        # The wrapper has already reserved this exact fresh directory atomically.
        "exist_ok": True,
    }


def _verify_completed_outputs(output_dir: Path, trainer: Any) -> dict[str, Any]:
    """Fail closed unless Ultralytics produced the exact frozen 100-epoch artifact set."""
    weights_dir = output_dir / "weights"
    for required in (weights_dir / "best.pt", weights_dir / "last.pt"):
        if not required.is_file():
            raise RuntimeError(f"completed training is missing required checkpoint: {required}")

    epoch_paths = sorted(
        weights_dir.glob("epoch*.pt"),
        key=lambda path: int(_EPOCH_CHECKPOINT_RE.fullmatch(path.name).group(1))
        if _EPOCH_CHECKPOINT_RE.fullmatch(path.name)
        else TRAIN_EPOCHS,
    )
    actual_names = [path.name for path in epoch_paths]
    expected_names = [f"epoch{epoch}.pt" for epoch in range(TRAIN_EPOCHS)]
    if actual_names != expected_names:
        missing = sorted(set(expected_names) - set(actual_names))
        unexpected = sorted(set(actual_names) - set(expected_names))
        raise RuntimeError(
            "training did not retain exactly one checkpoint for each epoch 0..99: "
            f"count={len(actual_names)} missing={missing[:10]} unexpected={unexpected[:10]}"
        )

    results_csv = output_dir / "results.csv"
    if not results_csv.is_file():
        raise RuntimeError(f"completed training is missing results.csv: {results_csv}")
    with results_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != TRAIN_EPOCHS:
        raise RuntimeError(f"results.csv must contain exactly {TRAIN_EPOCHS} epochs, got {len(rows)}")
    epochs = []
    for row_number, row in enumerate(rows, start=1):
        try:
            values = {key: float(value) for key, value in row.items()}
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"results.csv row {row_number} contains a non-numeric value") from exc
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError(f"results.csv row {row_number} contains a non-finite value")
        epochs.append(int(values["epoch"]))
    if epochs != list(range(1, TRAIN_EPOCHS + 1)):
        raise RuntimeError(f"results.csv epoch sequence must be 1..{TRAIN_EPOCHS}, got {epochs[:5]}...{epochs[-5:]}")

    trainer_epoch = int(getattr(trainer, "epoch", -1))
    if trainer_epoch != TRAIN_EPOCHS - 1:
        raise RuntimeError(f"trainer stopped at zero-based epoch {trainer_epoch}, expected {TRAIN_EPOCHS - 1}")
    return {
        "results_csv": str(results_csv),
        "results_csv_sha256": sha256_file(results_csv),
        "results_row_count": len(rows),
        "epoch_checkpoint_count": len(epoch_paths),
        "epoch_checkpoint_range": [0, TRAIN_EPOCHS - 1],
        "trainer_epoch_zero_based": trainer_epoch,
    }


def _reset_depth_calibration_for_training(yolo_model: Any) -> dict[str, Any]:
    """Reset inherited eval-only calibration so train loss and saved epoch scale agree."""
    torch_model = getattr(yolo_model, "model", None)
    if torch_model is None or not hasattr(torch_model, "modules"):
        raise ValueError("YOLO wrapper does not expose a torch model for depth calibration reset")
    heads = [module for module in torch_model.modules() if hasattr(module, "cal_a") and hasattr(module, "cal_b")]
    if len(heads) != 1:
        raise ValueError(f"expected exactly one depth calibration head, got {len(heads)}")
    head = heads[0]
    before = {
        "cal_a": float(head.cal_a.detach().cpu().item()),
        "cal_b": float(head.cal_b.detach().cpu().item()),
    }
    import torch

    with torch.no_grad():
        head.cal_a.fill_(1.0)
        head.cal_b.zero_()
    after = {
        "cal_a": float(head.cal_a.detach().cpu().item()),
        "cal_b": float(head.cal_b.detach().cpu().item()),
    }
    if after != {"cal_a": 1.0, "cal_b": 0.0}:
        raise RuntimeError(f"failed to reset depth calibration to identity: {after}")
    return {
        "reason": "training loss supervises uncalibrated depth; epoch checkpoints must not retain source eval scale",
        "source": before,
        "training": after,
    }


def run_training(
    config: TrainingConfig,
    *,
    yolo_factory: Callable[[str], Any] | None = None,
    environment_reader: Callable[[], dict[str, Any]] = _environment,
) -> dict[str, Any]:
    """Run one frozen YOLO26-Depth fine-tune and persist its full provenance."""
    model_path = config.model.resolve()
    data_path = config.data.resolve()
    output_dir = config.output_dir.resolve()
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"missing .pt source checkpoint: {model_path}")
    if not data_path.is_file() or data_path.suffix.lower() not in {".yaml", ".yml"}:
        raise FileNotFoundError(f"missing dataset YAML: {data_path}")
    data = _validate_data_yaml(data_path)
    overrides = _train_overrides(
        TrainingConfig(
            model=model_path,
            data=data_path,
            output_dir=output_dir,
            device=config.device,
            optimizer=config.optimizer,
            lr0=config.lr0,
            batch=config.batch,
            workers=config.workers,
            dlam=config.dlam,
        )
    )

    conversion_manifest = data_path.parent / "conversion_manifest.json"

    from ultralytics.cfg import DEFAULT_CFG_DICT

    effective_args = {**DEFAULT_CFG_DICT, **overrides, "model": str(model_path), "task": "depth", "mode": "train"}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "status": "running",
        "source_checkpoint": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
        },
        "dataset": {
            "yaml": str(data_path),
            "yaml_sha256": sha256_file(data_path),
            "declared_path": data.get("path"),
            "splits": {key: data.get(key) for key in ("train", "val", "test") if data.get(key)},
            "conversion_manifest": str(conversion_manifest) if conversion_manifest.is_file() else None,
            "conversion_manifest_sha256": sha256_file(conversion_manifest) if conversion_manifest.is_file() else None,
            "camera_scope": "front-only",
        },
        "output_dir": str(output_dir),
        "effective_train_args": _jsonable(effective_args),
        "environment": environment_reader(),
        "selection_contract": {
            "ultralytics_best_pt": "pre-calibration validation delta1",
            "ultralytics_alignment": "per-image median",
            "is_raw_scale_best": False,
            "raw_scale_selection": "evaluate every epoch*.pt with evaluate_depth.py align=none",
        },
        "lane": {
            "name": "front-only-metric-scale",
            "camera_scope": "front-only",
            "dlam": TRAIN_DLAM,
            "dlam_note": "intentional deviation from the default dlam=1 scale-invariant lane",
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    manifest_path = output_dir / "training_manifest.json"
    _write_manifest(manifest_path, manifest)

    try:
        if yolo_factory is None:
            from ultralytics import YOLO

            yolo_factory = YOLO
        model = yolo_factory(str(model_path))
        if getattr(model, "task", None) != "depth":
            raise ValueError(f"source checkpoint task must be depth, got {getattr(model, 'task', None)!r}")
        manifest["training_calibration"] = _reset_depth_calibration_for_training(model)
        _write_manifest(manifest_path, manifest)
        model.train(**overrides)
        trainer = getattr(model, "trainer", None)
        actual_save_dir = Path(getattr(trainer, "save_dir", output_dir)).resolve()
        if actual_save_dir != output_dir:
            raise RuntimeError(f"Ultralytics wrote unexpected run directory {actual_save_dir}, expected {output_dir}")

        completion = _verify_completed_outputs(output_dir, trainer)
        weights_dir = output_dir / "weights"
        checkpoint_paths = [path for path in (weights_dir / "best.pt", weights_dir / "last.pt") if path.is_file()]
        checkpoint_paths.extend(sorted(weights_dir.glob("epoch*.pt")))
        manifest["status"] = "completed"
        manifest["completed_at"] = _utc_now()
        manifest["completion"] = completion
        manifest["checkpoints"] = [inspect_checkpoint(path) for path in checkpoint_paths]
        manifest["epoch_checkpoint_count"] = completion["epoch_checkpoint_count"]
        _write_manifest(manifest_path, manifest)
        return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failed_at"] = _utc_now()
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_manifest(manifest_path, manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a frozen 100-epoch YOLO26-Depth fine-tune with auditable provenance."
    )
    parser.add_argument("--model", type=Path, required=True, help="Official YOLO26-Depth .pt checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="Absolute DiscoverMonoDepth dataset YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh exact Ultralytics run directory.")
    parser.add_argument("--device", required=True, help="Explicit Ultralytics device, for example 0 or cpu.")
    parser.add_argument(
        "--optimizer", required=True, help=f"Explicit optimizer; frozen main lane requires {TRAIN_OPTIMIZER}."
    )
    parser.add_argument("--lr0", type=float, required=True, help=f"Frozen main-lane LR ({TRAIN_LR0:g}).")
    parser.add_argument("--batch", type=int, required=True, help="Explicit positive batch size.")
    parser.add_argument("--workers", type=int, required=True, help="Explicit non-negative dataloader worker count.")
    parser.add_argument(
        "--dlam", type=float, required=True, help="Depth SILog scale term; frozen metric-scale lane requires 0.0."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest = run_training(
        TrainingConfig(
            model=args.model,
            data=args.data,
            output_dir=args.output_dir,
            device=args.device,
            optimizer=args.optimizer,
            lr0=args.lr0,
            batch=args.batch,
            workers=args.workers,
            dlam=args.dlam,
        )
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
