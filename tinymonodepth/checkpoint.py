from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .hashing import sha256_file


def _jsonable(value: Any) -> Any:
    """Convert checkpoint metadata into deterministic JSON-compatible values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (RuntimeError, TypeError, ValueError):
            pass
    return str(value)


def _depth_calibration(model: Any) -> tuple[float | None, float | None]:
    """Return the single depth head's calibration buffers without importing its concrete class."""
    if model is None or not hasattr(model, "modules"):
        return None, None
    heads = [module for module in model.modules() if hasattr(module, "cal_a") and hasattr(module, "cal_b")]
    if not heads:
        return None, None
    if len(heads) != 1:
        raise ValueError(f"checkpoint contains {len(heads)} modules with depth calibration buffers")
    head = heads[0]
    return float(head.cal_a.detach().cpu().item()), float(head.cal_b.detach().cpu().item())


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read auditable identity, selection, and scale-calibration metadata from a YOLO depth checkpoint."""
    import torch

    checkpoint_path = Path(path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint root must be a mapping: {checkpoint_path}")
    model = checkpoint.get("ema") or checkpoint.get("model")
    cal_a, cal_b = _depth_calibration(model)
    train_metrics = checkpoint.get("train_metrics") or {}
    fitness = train_metrics.get("fitness") if isinstance(train_metrics, dict) else None
    model_args = getattr(model, "args", {}) if model is not None else {}
    return {
        "path": str(checkpoint_path),
        "sha256": sha256_file(checkpoint_path),
        "size_bytes": checkpoint_path.stat().st_size,
        "epoch": _jsonable(checkpoint.get("epoch")),
        "fitness": _jsonable(fitness),
        "best_fitness": _jsonable(checkpoint.get("best_fitness")),
        "task": _jsonable(getattr(model, "task", None) or (model_args or {}).get("task")),
        "cal_a": cal_a,
        "cal_b": cal_b,
        "depth_calibration": _jsonable(checkpoint.get("depth_calibration")),
        "ultralytics_version": _jsonable(checkpoint.get("version")),
        "train_args": _jsonable(checkpoint.get("train_args") or model_args),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect YOLO26-Depth checkpoint identity and calibration metadata.")
    parser.add_argument("checkpoints", nargs="+", help="One or more .pt checkpoints.")
    parser.add_argument("--output", help="Optional fresh JSON output path.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = {
        "schema_version": 1,
        "checkpoints": [inspect_checkpoint(path) for path in args.checkpoints],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(f"refusing to overwrite checkpoint report: {output}")
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
