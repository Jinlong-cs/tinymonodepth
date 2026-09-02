from __future__ import annotations

import argparse
import glob
import json
import math
import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .checkpoint import inspect_checkpoint
from .hashing import sha256_file
from .preprocess import IMAGE_SUFFIXES

MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 8.0
DEPTH_BUCKETS = ((0.2, 2.0), (2.0, 5.0), (5.0, 8.0))
METRIC_KEYS = ("epe_m", "rmse_m", "abs_rel", "delta1", "delta2", "delta3", "signed_bias_m", "scale_ratio", "coverage")


@dataclass(frozen=True)
class DepthPair:
    image: Path
    depth: Path
    scene: str


@dataclass
class MetricAccumulator:
    pixel_count: int = 0
    covered_count: int = 0
    abs_error_sum: float = 0.0
    squared_error_sum: float = 0.0
    abs_rel_sum: float = 0.0
    bias_sum: float = 0.0
    prediction_sum: float = 0.0
    target_sum: float = 0.0
    delta_counts: list[int] = field(default_factory=lambda: [0, 0, 0])
    image_metrics: list[dict[str, float]] = field(default_factory=list)

    def update(self, prediction: np.ndarray, target: np.ndarray, covered: np.ndarray) -> None:
        if target.size == 0:
            return
        prediction64 = prediction.astype(np.float64, copy=False)
        target64 = target.astype(np.float64, copy=False)
        difference = prediction64 - target64
        absolute = np.abs(difference)
        ratio = np.maximum(prediction64 / target64, target64 / prediction64)
        thresholds = (1.25, 1.25**2, 1.25**3)
        count = int(target64.size)
        self.pixel_count += count
        self.covered_count += int(covered.sum())
        self.abs_error_sum += float(absolute.sum())
        self.squared_error_sum += float(np.square(difference).sum())
        self.abs_rel_sum += float((absolute / target64).sum())
        self.bias_sum += float(difference.sum())
        self.prediction_sum += float(prediction64.sum())
        self.target_sum += float(target64.sum())
        counts = [int((ratio < threshold).sum()) for threshold in thresholds]
        self.delta_counts = [old + new for old, new in zip(self.delta_counts, counts)]
        self.image_metrics.append(
            {
                "epe_m": float(absolute.mean()),
                "rmse_m": float(np.sqrt(np.square(difference).mean())),
                "abs_rel": float((absolute / target64).mean()),
                "delta1": counts[0] / count,
                "delta2": counts[1] / count,
                "delta3": counts[2] / count,
                "signed_bias_m": float(difference.mean()),
                "scale_ratio": float(prediction64.sum() / target64.sum()),
                "coverage": float(covered.mean()),
            }
        )

    def report(self) -> dict[str, Any]:
        if self.pixel_count == 0:
            return {"pixel_count": 0, "image_count": 0, "pixel_pooled": None, "per_image": None}
        pixel_pooled = {
            "epe_m": self.abs_error_sum / self.pixel_count,
            "rmse_m": math.sqrt(self.squared_error_sum / self.pixel_count),
            "abs_rel": self.abs_rel_sum / self.pixel_count,
            "delta1": self.delta_counts[0] / self.pixel_count,
            "delta2": self.delta_counts[1] / self.pixel_count,
            "delta3": self.delta_counts[2] / self.pixel_count,
            "signed_bias_m": self.bias_sum / self.pixel_count,
            "scale_ratio": self.prediction_sum / self.target_sum,
            "coverage": self.covered_count / self.pixel_count,
        }
        per_image = {
            key: float(np.mean([metrics[key] for metrics in self.image_metrics])) for key in METRIC_KEYS
        }
        return {
            "pixel_count": self.pixel_count,
            "image_count": len(self.image_metrics),
            "pixel_pooled": pixel_pooled,
            "per_image": per_image,
        }


def _dataset_root(data: dict[str, Any], yaml_path: Path) -> Path:
    declared = data.get("path")
    root = Path(declared) if declared else yaml_path.parent
    if not root.is_absolute():
        root = yaml_path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    return root


def _images_from_entry(entry: str, root: Path) -> list[Path]:
    path = Path(entry)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if path.is_dir():
        return sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)
    if path.is_file() and path.suffix.lower() == ".txt":
        images = []
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            image = Path(value)
            images.append((image if image.is_absolute() else path.parent / image).resolve())
        return images
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    raise FileNotFoundError(f"dataset split entry does not resolve to images: {path}")


def _paired_depth(image: Path) -> tuple[Path, str]:
    parts = list(image.parts)
    indices = [index for index, value in enumerate(parts) if value == "images"]
    if not indices:
        raise ValueError(f"image path must contain an images directory: {image}")
    index = indices[-1]
    if len(parts) <= index + 3:
        raise ValueError(f"image path must contain images/<split>/<scene>: {image}")
    scene = parts[index + 2]
    parts[index] = "depth"
    return Path(*parts).with_suffix(".npy"), scene


def load_depth_pairs(data_yaml: str | Path, split: str = "test") -> tuple[list[DepthPair], dict[str, Any]]:
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"dataset YAML root must be a mapping: {yaml_path}")
    if data.get("camera_scope") not in {"front-only", "mixed-front-rear"}:
        raise ValueError("dataset YAML must declare camera_scope: front-only or mixed-front-rear")
    if not data.get(split):
        raise ValueError(f"dataset YAML has no non-empty {split!r} split")
    root = _dataset_root(data, yaml_path)
    entries = data[split] if isinstance(data[split], list) else [data[split]]
    images = [image for entry in entries for image in _images_from_entry(str(entry), root)]
    if not images:
        raise ValueError(f"dataset split {split!r} contains no images")
    pairs = []
    seen: set[Path] = set()
    for image in images:
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileNotFoundError(f"missing or unsupported image: {image}")
        if image in seen:
            raise ValueError(f"duplicate image in dataset split: {image}")
        seen.add(image)
        depth, scene = _paired_depth(image)
        if not depth.is_file():
            raise FileNotFoundError(f"missing paired float NPY depth for {image}: {depth}")
        pairs.append(DepthPair(image=image, depth=depth, scene=scene))
    metadata = {
        "yaml": str(yaml_path),
        "yaml_sha256": sha256_file(yaml_path),
        "root": str(root),
        "split": split,
        "camera_scope": data.get("camera_scope"),
        "image_count": len(pairs),
    }
    conversion_manifest = yaml_path.parent / "conversion_manifest.json"
    if conversion_manifest.is_file():
        metadata["conversion_manifest"] = str(conversion_manifest)
        metadata["conversion_manifest_sha256"] = sha256_file(conversion_manifest)
    return pairs, metadata


def _load_target(pair: DepthPair) -> np.ndarray:
    target = np.load(pair.depth, allow_pickle=False)
    if target.ndim != 2 or target.dtype.kind != "f":
        raise ValueError(f"depth target must be a 2D floating-point NPY: {pair.depth}")
    return target.astype(np.float32, copy=False)


def _safe_prediction(prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    covered = np.isfinite(prediction) & (prediction > 0)
    safe = np.where(covered, prediction, MAX_DEPTH_M)
    return safe.astype(np.float32, copy=False), covered


def _depth_from_result(result: Any, pair: DepthPair) -> np.ndarray:
    """Extract the native-geometry depth tensor from the Ultralytics 8.4.130 Results API."""
    if result.depth is None:
        raise ValueError(f"Ultralytics Results has no depth output for {pair.image}")
    result_path = Path(result.path).resolve()
    if result_path != pair.image:
        raise ValueError(f"prediction order/path mismatch: expected {pair.image}, got {result_path}")
    return result.depth.data.detach().float().cpu().numpy()


def _default_predictor(
    checkpoint: Path, pairs: Sequence[DepthPair], imgsz: tuple[int, int], device: str, batch: int
) -> Iterator[np.ndarray]:
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "depth":
        raise ValueError(f"checkpoint task must be depth, got {model.task!r}: {checkpoint}")
    # Ultralytics treats ``list[str]`` as an in-memory image source and emits the
    # entire list as one batch, bypassing its ``batch`` argument. Chunk the list
    # explicitly so a long validation split cannot become one GPU batch.
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        results = model.predict(
            source=[str(pair.image) for pair in chunk],
            imgsz=list(imgsz),
            device=device,
            batch=batch,
            stream=True,
            verbose=False,
            save=False,
        )
        for pair, result in zip(chunk, results, strict=True):
            yield _depth_from_result(result, pair)


def evaluate_checkpoint(
    checkpoint: Path,
    pairs: Sequence[DepthPair],
    *,
    imgsz: tuple[int, int],
    device: str,
    batch: int,
    predictor: Callable[[Path, Sequence[DepthPair], tuple[int, int], str, int], Iterable[np.ndarray]],
    checkpoint_reader: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    overall = MetricAccumulator()
    scenes: dict[str, MetricAccumulator] = {}
    buckets = {f"({lower:g},{upper:g}]m": MetricAccumulator() for lower, upper in DEPTH_BUCKETS}
    predictions = iter(predictor(checkpoint, pairs, imgsz, device, batch))
    for pair in pairs:
        try:
            prediction = np.asarray(next(predictions)).squeeze()
        except StopIteration as exc:
            raise ValueError(f"predictor returned fewer results than dataset pairs for {checkpoint}") from exc
        target = _load_target(pair)
        if prediction.ndim != 2 or prediction.shape != target.shape:
            raise ValueError(
                f"prediction/target shape mismatch for {pair.image}: {prediction.shape} versus {target.shape}"
            )
        valid_target = np.isfinite(target) & (target > MIN_DEPTH_M) & (target <= MAX_DEPTH_M)
        if not valid_target.any():
            continue
        safe, covered = _safe_prediction(prediction)
        overall.update(safe[valid_target], target[valid_target], covered[valid_target])
        scenes.setdefault(pair.scene, MetricAccumulator()).update(
            safe[valid_target], target[valid_target], covered[valid_target]
        )
        for lower, upper in DEPTH_BUCKETS:
            bucket_mask = valid_target & (target > lower) & (target <= upper)
            label = f"({lower:g},{upper:g}]m"
            buckets[label].update(safe[bucket_mask], target[bucket_mask], covered[bucket_mask])
    try:
        next(predictions)
    except StopIteration:
        pass
    else:
        raise ValueError(f"predictor returned more results than dataset pairs for {checkpoint}")
    aggregate = overall.report()
    if aggregate["pixel_count"] == 0:
        raise ValueError(f"no valid target pixels in {MIN_DEPTH_M:g}..{MAX_DEPTH_M:g} m for {checkpoint}")
    return {
        "checkpoint": checkpoint_reader(checkpoint),
        "aggregate": aggregate,
        "depth_buckets": {label: accumulator.report() for label, accumulator in buckets.items()},
        "per_scene": {scene: scenes[scene].report() for scene in sorted(scenes)},
    }


def resolve_checkpoints(values: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    for raw in values:
        value = str(raw)
        path = Path(value)
        if path.is_dir():
            matches = sorted(path.resolve().glob("epoch*.pt"))
        elif path.is_file():
            matches = [path.resolve()]
        else:
            matches = [Path(match).resolve() for match in sorted(glob.glob(value))]
        if not matches:
            raise FileNotFoundError(f"checkpoint input matched no files: {value}")
        for match in matches:
            if not match.is_file() or match.suffix.lower() != ".pt":
                raise FileNotFoundError(f"checkpoint must be a .pt file: {match}")
            if match not in resolved:
                resolved.append(match)
    return resolved


def evaluate_checkpoints(
    checkpoints: Sequence[str | Path],
    data_yaml: str | Path,
    output_dir: str | Path,
    *,
    split: str = "test",
    imgsz: tuple[int, int] = (352, 640),
    device: str = "cpu",
    batch: int = 1,
    rank_by: str = "pixel-pooled",
    predictor: Callable[[Path, Sequence[DepthPair], tuple[int, int], str, int], Iterable[np.ndarray]] = _default_predictor,
    checkpoint_reader: Callable[[Path], dict[str, Any]] = inspect_checkpoint,
) -> dict[str, Any]:
    if batch <= 0:
        raise ValueError("batch must be positive")
    if len(imgsz) != 2 or any(value <= 0 for value in imgsz):
        raise ValueError("imgsz must be positive height and width")
    if rank_by not in {"pixel-pooled", "per-image"}:
        raise ValueError("rank_by must be pixel-pooled or per-image")
    checkpoint_paths = resolve_checkpoints(checkpoints)
    pairs, dataset = load_depth_pairs(data_yaml, split)
    destination = Path(output_dir).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)

    reports = [
        evaluate_checkpoint(
            checkpoint,
            pairs,
            imgsz=imgsz,
            device=device,
            batch=batch,
            predictor=predictor,
            checkpoint_reader=checkpoint_reader,
        )
        for checkpoint in checkpoint_paths
    ]
    aggregation_key = "pixel_pooled" if rank_by == "pixel-pooled" else "per_image"
    reports.sort(key=lambda report: report["aggregate"][aggregation_key]["epe_m"])
    ranking = [
        {
            "rank": index,
            "checkpoint": report["checkpoint"]["path"],
            "sha256": report["checkpoint"]["sha256"],
            "raw_epe_m": report["aggregate"][aggregation_key]["epe_m"],
        }
        for index, report in enumerate(reports, start=1)
    ]
    best_source = Path(ranking[0]["checkpoint"])
    best_copy = destination / "raw_epe_best.pt"
    shutil.copy2(best_source, best_copy)
    source_sha = sha256_file(best_source)
    copied_sha = sha256_file(best_copy)
    if source_sha != copied_sha:
        best_copy.unlink(missing_ok=True)
        raise RuntimeError("raw-EPE best checkpoint copy hash mismatch")
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "alignment": "none",
            "prediction_api": "Ultralytics 8.4.130 Results.depth.data restored to original image geometry",
            "inference_imgsz_hw": list(imgsz),
            "valid_target": f"finite and >{MIN_DEPTH_M:g} m and <={MAX_DEPTH_M:g} m",
            "invalid_prediction": f"non-finite or non-positive predictions are replaced by {MAX_DEPTH_M:g} m",
            "finite_prediction_clamp_m": None,
            "epe_definition": "mean absolute depth error in metres",
            "scale_ratio_definition": "sum(prediction_m) / sum(target_m)",
            "rank_by": f"{rank_by} raw EPE",
        },
        "dataset": dataset,
        "checkpoints": reports,
        "ranking": ranking,
        "raw_best": {
            "source": str(best_source.resolve()),
            "source_sha256": source_sha,
            "copy": str(best_copy),
            "copy_sha256": copied_sha,
        },
    }
    report_path = destination / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rank YOLO26-Depth checkpoints by raw, unaligned metric-depth EPE."
    )
    parser.add_argument("checkpoints", nargs="+", help="Checkpoint files, glob patterns, or a directory of epoch*.pt.")
    parser.add_argument("--data", type=Path, required=True, help="Front-only dataset YAML containing the test split.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh evaluation output directory.")
    parser.add_argument("--split", default="test", help="Untouched measured split; default: test.")
    parser.add_argument("--imgsz", type=int, nargs=2, default=[352, 640], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--device", default="cpu", help="Explicit Ultralytics inference device.")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rank-by", choices=("pixel-pooled", "per-image"), default="pixel-pooled")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = evaluate_checkpoints(
        checkpoints=args.checkpoints,
        data_yaml=args.data,
        output_dir=args.output_dir,
        split=args.split,
        imgsz=tuple(args.imgsz),
        device=args.device,
        batch=args.batch,
        rank_by=args.rank_by,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
