from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import yaml
from PIL import Image

from ultralytics.data.augment import LetterBox
from ultralytics.data.build import build_dataloader
from ultralytics.data.dataset import DepthDataset
from ultralytics.models.yolo.depth.train import DepthTrainer
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .checkpoint import inspect_checkpoint
from .diagnostics import DEFAULT_QUANTILE_CAPACITY, run_diagnostics
from .evaluation import DepthPair, load_depth_pairs
from .hashing import sha256_file
from .training import _reset_depth_calibration_for_training

NATIVE_HW = (352, 640)
MICRO_BATCH = 8
MICRO_NBS = 8
MICRO_EPOCHS = 250
UPDATES_PER_EPOCH = 8
TOTAL_UPDATES = 2000
SNAPSHOT_INTERVAL = 200
SNAPSHOT_STEPS = tuple(range(SNAPSHOT_INTERVAL, TOTAL_UPDATES + 1, SNAPSHOT_INTERVAL))
MICRO_SEED = 42

SOURCE_DATA_YAML_SHA256 = "e57efef42c12b68bce6f30c8cdf20198607575f9bbd7c9f574993fcdf0bad6a8"
SOURCE_TRAIN_LIST_SHA256 = "ab6d766b9e5a5a9a28baeb611efecab5da8e4d34fe50887021f33bce83a6e7ab"
SOURCE_CONVERSION_RECORDS_SHA256 = "e5a488dcba796ed9a4464139d4baf25872052f1ed4e7c530b19293b7e3d32645"
SOURCE_DATASET_IDENTITY_SHA256 = "4a235a90689dabc6a32df8335c3cc2ec6ba3d65bfd83d6322794840ca12980cc"
OFFICIAL_PT_SHA256 = "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9"
SOURCE_TRAIN_COUNT = 2903
SOURCE_SCENE_COUNTS = {
    "corridor_newrig_20260824_142655": 1188,
    "floor19_2_front_train": 1193,
    "office_newrig_20260824_143550": 522,
}
SCENE_QUOTAS = {
    "corridor_newrig_20260824_142655": 26,
    "floor19_2_front_train": 26,
    "office_newrig_20260824_143550": 12,
}

FINAL_EPE_MAX_M = 0.10
FINAL_SCALE_RATIO_RANGE = (0.98, 1.02)
FINAL_PRED_GT_8M_MAX_FRACTION = 0.001
FINAL_COVERAGE = 1.0

_FRAME_NAME_RE = re.compile(r"^(?P<frame_index>\d+)_(?P<timestamp_ns>\d+)$")


@dataclass(frozen=True)
class PrepareConfig:
    data: Path
    output_dir: Path


@dataclass(frozen=True)
class RunConfig:
    model: Path
    output_dir: Path
    device: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (RuntimeError, TypeError, ValueError):
            pass
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON manifest root must be a mapping: {path}")
    return payload


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def parse_frame_identity(path: str | Path) -> tuple[int, int]:
    """Return ``(frame_index, timestamp_ns)`` from the frozen filename contract."""
    candidate = Path(path)
    match = _FRAME_NAME_RE.fullmatch(candidate.stem)
    if match is None:
        raise ValueError(
            "micro-overfit filenames must be <frame_index>_<timestamp_ns>.<suffix>: "
            f"{candidate}"
        )
    return int(match.group("frame_index")), int(match.group("timestamp_ns"))


def _pair_sort_key(pair: DepthPair) -> tuple[int, int, str]:
    frame_index, timestamp_ns = parse_frame_identity(pair.image)
    return timestamp_ns, frame_index, str(pair.image)


def _verify_frozen_source_metadata(data_yaml: Path) -> dict[str, Any]:
    """Verify the frozen front list and release identity behind the pinned dataset YAML."""
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"dataset YAML root must be a mapping: {data_yaml}")
    if payload.get("camera_scope") != "front-only":
        raise ValueError("Stage B source dataset must declare camera_scope: front-only")
    root_value = payload.get("path")
    root = Path(root_value) if root_value else data_yaml.parent
    root = (root if root.is_absolute() else data_yaml.parent / root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"frozen dataset root is missing: {root}")

    train_entries = payload.get("train")
    train_entries = train_entries if isinstance(train_entries, list) else [train_entries]
    if len(train_entries) != 1 or not isinstance(train_entries[0], str):
        raise ValueError("Stage B requires exactly one frozen front train-list entry")
    train_list = Path(train_entries[0])
    train_list = (train_list if train_list.is_absolute() else root / train_list).resolve()
    expected_train_list = (root / "views" / "front" / "train.txt").resolve()
    if train_list != expected_train_list or not train_list.is_file():
        raise ValueError(f"front train list path drift: got {train_list}, expected {expected_train_list}")
    train_list_sha = sha256_file(train_list)
    if train_list_sha != SOURCE_TRAIN_LIST_SHA256:
        raise ValueError(
            f"front train list SHA mismatch: got {train_list_sha}, expected {SOURCE_TRAIN_LIST_SHA256}"
        )
    train_rows = [
        line.strip()
        for line in train_list.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(train_rows) != SOURCE_TRAIN_COUNT or len(set(train_rows)) != SOURCE_TRAIN_COUNT:
        raise ValueError(
            f"front train list must contain {SOURCE_TRAIN_COUNT} unique rows, got "
            f"{len(train_rows)}/{len(set(train_rows))}"
        )

    conversion_records = root / "conversion_manifest.jsonl"
    if not conversion_records.is_file():
        raise FileNotFoundError(f"missing frozen conversion records: {conversion_records}")
    conversion_sha = sha256_file(conversion_records)
    if conversion_sha != SOURCE_CONVERSION_RECORDS_SHA256:
        raise ValueError(
            f"conversion records SHA mismatch: got {conversion_sha}, expected {SOURCE_CONVERSION_RECORDS_SHA256}"
        )

    domain_manifest_path = root / "domain_views_manifest.json"
    domain_manifest = _read_json(domain_manifest_path)
    dataset_identity = domain_manifest.get("dataset", {}).get("identity_sha256")
    validation_identity = domain_manifest.get("validation", {}).get("dataset_identity_sha256")
    front_train = domain_manifest.get("domains", {}).get("front", {}).get("lists", {}).get("train", {})
    front_yaml = domain_manifest.get("yamls", {}).get("front", {})
    semantic_checks = {
        "dataset_identity": dataset_identity == SOURCE_DATASET_IDENTITY_SHA256,
        "validation_identity": validation_identity == SOURCE_DATASET_IDENTITY_SHA256,
        "front_train_path": front_train.get("path") == "views/front/train.txt",
        "front_train_count": front_train.get("count") == SOURCE_TRAIN_COUNT,
        "front_train_sha256": front_train.get("sha256") == SOURCE_TRAIN_LIST_SHA256,
        "front_yaml_path": front_yaml.get("path") == data_yaml.name,
        "front_yaml_sha256": front_yaml.get("sha256") == SOURCE_DATA_YAML_SHA256,
        "conversion_sha256": domain_manifest.get("dataset", {}).get("conversion_manifest_sha256")
        == SOURCE_CONVERSION_RECORDS_SHA256,
    }
    failed = sorted(name for name, passed in semantic_checks.items() if not passed)
    if failed:
        raise ValueError(f"frozen domain-view metadata drift: {failed}")
    return {
        "root": str(root),
        "dataset_identity_sha256": dataset_identity,
        "front_train_list": str(train_list),
        "front_train_list_sha256": train_list_sha,
        "front_train_count": len(train_rows),
        "conversion_records": str(conversion_records),
        "conversion_records_sha256": conversion_sha,
        "domain_views_manifest": str(domain_manifest_path),
        "domain_views_manifest_sha256": sha256_file(domain_manifest_path),
    }


def _verify_source_pair_read_only(pair: DepthPair) -> dict[str, Any]:
    """Read and validate a selected pair without invoking Ultralytics' JPEG repair path."""
    image = pair.image.resolve(strict=True)
    depth = pair.depth.resolve(strict=True)
    if image.stem != depth.stem:
        raise ValueError(f"image/depth stem mismatch: {image.name} vs {depth.name}")
    if image.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError(f"Stage B expects frozen JPEG images, got {image}")
    image_before = image.stat()
    with image.open("rb") as handle:
        handle.seek(-2, os.SEEK_END)
        if handle.read(2) != b"\xff\xd9":
            raise ValueError(
                f"JPEG lacks EOI marker and would trigger an upstream in-place repair; refusing source: {image}"
            )
    with Image.open(image) as opened:
        opened.verify()
    with Image.open(image) as opened:
        opened.load()
        image_format = opened.format
        image_size = opened.size
    image_after = image.stat()
    if (image_before.st_size, image_before.st_mtime_ns) != (image_after.st_size, image_after.st_mtime_ns):
        raise RuntimeError(f"source image changed during read-only validation: {image}")
    if image_format != "JPEG" or image_size != (NATIVE_HW[1], NATIVE_HW[0]):
        raise ValueError(
            f"source image must be native JPEG {(NATIVE_HW[1], NATIVE_HW[0])}, "
            f"got {image_format} {image_size}: {image}"
        )
    depth_before = depth.stat()
    loaded_depth = np.load(depth, mmap_mode="r", allow_pickle=False)
    if loaded_depth.ndim != 2 or loaded_depth.dtype.kind != "f" or tuple(loaded_depth.shape) != NATIVE_HW:
        raise ValueError(
            f"source depth must be native 2D floating NPY {NATIVE_HW}, "
            f"got shape={loaded_depth.shape} dtype={loaded_depth.dtype}: {depth}"
        )
    if not bool(np.isfinite(loaded_depth).all()):
        raise ValueError(f"source depth contains non-finite values: {depth}")
    del loaded_depth
    depth_after = depth.stat()
    if (depth_before.st_size, depth_before.st_mtime_ns) != (depth_after.st_size, depth_after.st_mtime_ns):
        raise RuntimeError(f"source depth changed during read-only validation: {depth}")
    return {
        "image": str(image),
        "depth": str(depth),
        "image_sha256": sha256_file(image),
        "depth_sha256": sha256_file(depth),
    }


def temporal_stratified_subset(
    pairs: Sequence[DepthPair],
    quotas: Mapping[str, int],
    *,
    expected_scene_counts: Mapping[str, int] | None = None,
) -> tuple[list[DepthPair], dict[str, Any]]:
    """Select deterministic time ranks using the frozen ``floor((j+0.5)*N/K)`` rule."""
    if not pairs:
        raise ValueError("cannot select a temporal subset from an empty pair list")
    if not quotas or any(not isinstance(value, int) or value <= 0 for value in quotas.values()):
        raise ValueError("every temporal scene quota must be a positive integer")

    grouped: dict[str, list[DepthPair]] = {scene: [] for scene in quotas}
    unexpected = set()
    for pair in pairs:
        if pair.image.stem != pair.depth.stem:
            raise ValueError(f"image/depth stem mismatch: {pair.image.name} vs {pair.depth.name}")
        if pair.scene not in grouped:
            unexpected.add(pair.scene)
            continue
        grouped[pair.scene].append(pair)
    if unexpected:
        raise ValueError(f"unexpected source scenes: {sorted(unexpected)}")
    missing = [scene for scene, group in grouped.items() if not group]
    if missing:
        raise ValueError(f"source dataset is missing quota scenes: {missing}")

    actual_counts = {scene: len(grouped[scene]) for scene in sorted(grouped)}
    if expected_scene_counts is not None and actual_counts != dict(sorted(expected_scene_counts.items())):
        raise ValueError(
            f"frozen source scene counts changed: got {actual_counts}, "
            f"expected {dict(sorted(expected_scene_counts.items()))}"
        )

    selected: list[DepthPair] = []
    scene_records: dict[str, Any] = {}
    digest = hashlib.sha256()
    for scene in sorted(grouped):
        group = sorted(grouped[scene], key=_pair_sort_key)
        quota = quotas[scene]
        if len(group) < quota:
            raise ValueError(f"scene {scene} has {len(group)} rows but quota is {quota}")
        bins = []
        for bin_index in range(quota):
            lo = math.floor(bin_index * len(group) / quota)
            hi = math.floor((bin_index + 1) * len(group) / quota)
            if hi <= lo:
                raise RuntimeError(f"empty temporal bin for {scene} index {bin_index}: [{lo}, {hi})")
            selected_rank = math.floor((bin_index + 0.5) * len(group) / quota)
            if not lo <= selected_rank < hi:
                raise RuntimeError(
                    f"frozen midpoint rank escaped its temporal bin for {scene} index {bin_index}: "
                    f"rank={selected_rank}, bin=[{lo}, {hi})"
                )
            pair = group[selected_rank]
            frame_index, timestamp_ns = parse_frame_identity(pair.image)
            image_sha = sha256_file(pair.image)
            depth_sha = sha256_file(pair.depth)
            record = {
                "bin_index": bin_index,
                "source_rank_range": [lo, hi],
                "selected_source_rank": selected_rank,
                "frame_index": frame_index,
                "timestamp_ns": timestamp_ns,
                "source_image": str(pair.image.resolve()),
                "source_depth": str(pair.depth.resolve()),
                "image_sha256": image_sha,
                "depth_sha256": depth_sha,
            }
            bins.append(record)
            selected.append(pair)
            digest.update(
                (
                    f"{scene}\0{bin_index}\0{lo}\0{hi}\0{selected_rank}\0{frame_index}\0{timestamp_ns}"
                    f"\0{pair.image.resolve()}\0{image_sha}\0{pair.depth.resolve()}\0{depth_sha}\n"
                ).encode("utf-8")
            )
        scene_records[scene] = {
            "source_count": len(group),
            "quota": quota,
            "sort": ["timestamp_ns", "frame_index", "path"],
            "midpoint_rule": "floor((j + 0.5) * N / K)",
            "bins": bins,
        }
    selected.sort(key=lambda pair: (pair.scene, *_pair_sort_key(pair)))
    if len(selected) != sum(quotas.values()) or len({pair.image.resolve() for pair in selected}) != len(selected):
        raise RuntimeError("temporal subset is not the exact unique quota total")
    manifest = {
        "schema_version": 1,
        "method": "per-scene time sort with selected rank floor((j + 0.5) * N / K)",
        "source_count": len(pairs),
        "source_scene_counts": actual_counts,
        "scene_quotas": dict(sorted(quotas.items())),
        "selected_count": len(selected),
        "selected_scene_counts": dict(sorted(Counter(pair.scene for pair in selected).items())),
        "selection_sha256": digest.hexdigest(),
        "scenes": scene_records,
    }
    return selected, manifest


def _write_mini_yaml(path: Path, root: Path) -> None:
    payload = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "camera_scope": "front-only",
        "complete": True,
        "nc": 1,
        "names": ["depth"],
        "depth_scale": 1.0,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def build_symlink_mini_view(
    selected: Sequence[DepthPair],
    mini_root: str | Path,
) -> dict[str, Any]:
    """Build a fresh train/val view whose links resolve to the same selected source pairs."""
    if not selected:
        raise ValueError("cannot build an empty mini view")
    root = Path(mini_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    entries = []
    seen_destinations: set[Path] = set()
    source_records = {pair.image.resolve(): _verify_source_pair_read_only(pair) for pair in selected}
    for split in ("train", "val"):
        for pair in selected:
            image_target = pair.image.resolve()
            depth_target = pair.depth.resolve()
            image_link = root / "images" / split / pair.scene / pair.image.name
            depth_link = root / "depth" / split / pair.scene / pair.depth.name
            for target, link in ((image_target, image_link), (depth_target, depth_link)):
                if link in seen_destinations:
                    raise ValueError(f"duplicate mini-view destination: {link}")
                seen_destinations.add(link)
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(target)
                if not link.is_symlink() or link.resolve(strict=True) != target:
                    raise RuntimeError(f"failed to create exact source symlink {link} -> {target}")
            entries.append(
                {
                    "split": split,
                    "scene": pair.scene,
                    "image_link": str(image_link),
                    "depth_link": str(depth_link),
                    "source_image": str(image_target),
                    "source_depth": str(depth_target),
                    "image_sha256": source_records[image_target]["image_sha256"],
                    "depth_sha256": source_records[image_target]["depth_sha256"],
                }
            )
    yaml_path = root / "data.yaml"
    _write_mini_yaml(yaml_path, root)
    return {
        "schema_version": 1,
        "root": str(root),
        "data_yaml": str(yaml_path),
        "data_yaml_sha256": sha256_file(yaml_path),
        "selected_count": len(selected),
        "split_counts": dict(sorted(Counter(entry["split"] for entry in entries).items())),
        "entries": entries,
    }


class NativeDepthDataset(DepthDataset):
    """DepthDataset that refuses geometry drift and writes its label cache only to a run-owned path."""

    def __init__(self, *args: Any, label_cache_path: str | Path, **kwargs: Any) -> None:
        self.label_cache_path = Path(label_cache_path).resolve()
        self.label_cache_path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(*args, **kwargs)

    def get_labels(self) -> list[dict[str, Any]]:
        self.get_label_files()
        cache_path = self.label_cache_path
        cache, _exists = self._load_or_scan_cache(cache_path, self.get_cache_hash())
        cache = dict(cache)
        _nf, _nm, _ne, _nc, _total = cache.pop("results")
        labels = cache["labels"]
        if not labels:
            issues = "\n  ".join(sorted(set(cache.get("msgs", ())))) or "no error details"
            raise RuntimeError(f"No valid native depth images found in {cache_path}.\n  {issues}")
        for key in ("hash", "version", "msgs"):
            cache.pop(key, None)
        self.im_files = [label["im_file"] for label in labels]
        self.verify_labels(labels, cache_path)
        return labels

    def _load_depth(self, index: int) -> np.ndarray:
        depth = super()._load_depth(index)
        if tuple(depth.shape[:2]) != NATIVE_HW:
            raise ValueError(
                f"native micro-overfit refuses depth resize: expected {NATIVE_HW}, "
                f"got {tuple(depth.shape[:2])} for {self.depth_files_by_image[self.im_files[index]]}"
            )
        return depth

    def get_image_and_label(self, index: int) -> dict[str, Any]:
        label = super().get_image_and_label(index)
        original = tuple(int(value) for value in label["ori_shape"])
        resized = tuple(int(value) for value in label["resized_shape"])
        if original != NATIVE_HW or resized != NATIVE_HW:
            raise ValueError(
                "native micro-overfit refuses image resize: "
                f"expected ori/resized {NATIVE_HW}, got {original}/{resized} for {label['im_file']}"
            )
        if tuple(label["depth"].shape[:2]) != NATIVE_HW:
            raise RuntimeError(f"native depth drift after loading: {label['depth'].shape}")
        return label

    def build_transforms(self, hyp: Any = None):
        if self.augment is not False:
            raise ValueError("NativeDepthDataset requires augment=False")
        if self.rect is not False:
            raise ValueError("NativeDepthDataset requires rect=False")
        transforms = super().build_transforms(hyp)
        transforms[-2] = LetterBox(new_shape=NATIVE_HW, scale_fill=True, scaleup=False)
        return transforms


def _native_dataset(
    *,
    img_path: str | Path,
    data: dict[str, Any],
    cache_path: str | Path,
    batch: int = MICRO_BATCH,
    stride: int = 32,
    hyp: Any | None = None,
    prefix: str = "audit: ",
) -> NativeDepthDataset:
    return NativeDepthDataset(
        img_path=str(img_path),
        imgsz=NATIVE_HW[1],
        batch_size=batch,
        augment=False,
        hyp=copy(hyp or DEFAULT_CFG),
        rect=False,
        cache=False,
        single_cls=False,
        stride=stride,
        pad=0.0,
        prefix=prefix,
        task="depth",
        classes=None,
        data=data,
        fraction=1.0,
        label_cache_path=cache_path,
    )


def _resolved_membership(dataset: NativeDepthDataset) -> list[tuple[str, str]]:
    membership = []
    for image in dataset.im_files:
        depth = dataset.depth_files_by_image[image]
        membership.append((str(Path(image).resolve(strict=True)), str(Path(depth).resolve(strict=True))))
    return sorted(membership)


def _membership_sha256(membership: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for image, depth in membership:
        digest.update(f"{image}\0{depth}\n".encode("utf-8"))
    return digest.hexdigest()


def audit_native_loaders(
    data_yaml: str | Path,
    cache_dir: str | Path,
    *,
    expected_count: int = sum(SCENE_QUOTAS.values()),
    dataset_builder: Callable[..., NativeDepthDataset] = _native_dataset,
) -> dict[str, Any]:
    """Exhaustively prove native per-sample and batch shapes for both train and val."""
    yaml_path = Path(data_yaml).resolve()
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"mini-view YAML root must be a mapping: {yaml_path}")
    root = Path(payload["path"]).resolve()
    cache_root = Path(cache_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, NativeDepthDataset] = {}
    reports = {}
    for split in ("train", "val"):
        dataset = dataset_builder(
            img_path=root / "images" / split,
            data=payload,
            cache_path=cache_root / f"{split}.cache",
            batch=MICRO_BATCH,
            stride=32,
            prefix=colorstr(f"micro-{split}: "),
        )
        if len(dataset) != expected_count:
            raise ValueError(f"native {split} dataset count is {len(dataset)}, expected {expected_count}")
        if dataset.augment is not False or dataset.rect is not False or dataset.cache is not None:
            raise RuntimeError(f"native {split} dataset augmentation/rect/cache contract drifted")
        for index in range(len(dataset)):
            sample = dataset[index]
            if tuple(sample["img"].shape) != (3, *NATIVE_HW):
                raise RuntimeError(f"native {split} sample image shape drift: {sample['img'].shape}")
            if tuple(sample["depth"].shape) != (1, *NATIVE_HW):
                raise RuntimeError(f"native {split} sample depth shape drift: {sample['depth'].shape}")
        loader = build_dataloader(
            dataset,
            batch=MICRO_BATCH,
            workers=0,
            shuffle=False,
            rank=-1,
            drop_last=False,
            device="cpu",
        )
        batch = next(iter(loader))
        if tuple(batch["img"].shape) != (MICRO_BATCH, 3, *NATIVE_HW):
            raise RuntimeError(f"native {split} collated image shape drift: {batch['img'].shape}")
        if tuple(batch["depth"].shape) != (MICRO_BATCH, 1, *NATIVE_HW):
            raise RuntimeError(f"native {split} collated depth shape drift: {batch['depth'].shape}")
        if len(loader) != math.ceil(expected_count / MICRO_BATCH) or loader.drop_last:
            raise RuntimeError(f"native {split} dataloader batch/drop_last drift")
        membership = _resolved_membership(dataset)
        if len(set(membership)) != expected_count:
            raise ValueError(f"native {split} resolved membership is not unique")
        cache_path = cache_root / f"{split}.cache"
        if not cache_path.is_file() or not _is_relative_to(cache_path, cache_root):
            raise RuntimeError(f"native {split} cache is missing or outside run-owned cache root")
        reports[split] = {
            "count": len(dataset),
            "augment": dataset.augment,
            "rect": dataset.rect,
            "cache": dataset.cache,
            "sample_image_shape": [3, *NATIVE_HW],
            "sample_depth_shape": [1, *NATIVE_HW],
            "batch_image_shape": [MICRO_BATCH, 3, *NATIVE_HW],
            "batch_depth_shape": [MICRO_BATCH, 1, *NATIVE_HW],
            "batch_count": len(loader),
            "drop_last": loader.drop_last,
            "membership_sha256": _membership_sha256(membership),
            "label_cache": str(cache_path),
            "label_cache_sha256": sha256_file(cache_path),
        }
        datasets[split] = dataset
        if hasattr(loader, "close"):
            loader.close()
    train_membership = _resolved_membership(datasets["train"])
    val_membership = _resolved_membership(datasets["val"])
    if train_membership != val_membership:
        raise ValueError("native train and val resolved memberships differ")
    return {
        "schema_version": 1,
        "data_yaml": str(yaml_path),
        "data_yaml_sha256": sha256_file(yaml_path),
        "native_hw": list(NATIVE_HW),
        "expected_count": expected_count,
        "membership_identical": True,
        "membership_sha256": _membership_sha256(train_membership),
        "splits": reports,
    }


def _expected_snapshot_names() -> list[str]:
    return ["step0000.pt", *(f"step{step:04d}.pt" for step in SNAPSHOT_STEPS)]


def _depth_calibration(model: Any) -> dict[str, float]:
    candidate = unwrap_model(model)
    heads = [module for module in candidate.modules() if hasattr(module, "cal_a") and hasattr(module, "cal_b")]
    if len(heads) != 1:
        raise RuntimeError(f"expected exactly one depth calibration head, got {len(heads)}")
    return {
        "cal_a": float(heads[0].cal_a.detach().cpu().item()),
        "cal_b": float(heads[0].cal_b.detach().cpu().item()),
    }


def _assert_identity_calibration(model: Any, label: str) -> None:
    calibration = _depth_calibration(model)
    if calibration != {"cal_a": 1.0, "cal_b": 0.0}:
        raise RuntimeError(f"{label} depth calibration drifted from identity: {calibration}")


class NativeDepthTrainer(DepthTrainer):
    """Exact-step trainer that makes every forbidden Ultralytics recovery path fatal."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None) -> None:
        custom = dict(overrides or {})
        try:
            self.native_cache_dir = Path(custom.pop("_native_cache_dir")).resolve()
            self.snapshot_dir = Path(custom.pop("_snapshot_dir")).resolve()
        except KeyError as exc:
            raise ValueError(f"NativeDepthTrainer is missing required private override {exc.args[0]}") from exc
        self._pipeline_build_count = 0
        self.optimizer_update_count = 0
        self.snapshot_records: list[dict[str, Any]] = []
        super().__init__(cfg=cfg, overrides=custom, _callbacks=_callbacks)
        if self.ddp:
            raise ValueError("Stage B micro-overfit requires one process and forbids DDP")
        if not self.native_cache_dir.is_dir():
            raise FileNotFoundError(f"prepared run-owned cache directory is missing: {self.native_cache_dir}")
        if not self.snapshot_dir.is_dir():
            raise FileNotFoundError(f"fresh snapshot directory is missing: {self.snapshot_dir}")

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        if mode not in {"train", "val"}:
            raise ValueError(f"unsupported native dataset mode: {mode}")
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return NativeDepthDataset(
            img_path=img_path,
            imgsz=NATIVE_HW[1],
            batch_size=batch or MICRO_BATCH,
            augment=False,
            hyp=copy(self.args),
            rect=False,
            cache=False,
            single_cls=False,
            stride=stride,
            pad=0.0,
            prefix=colorstr(f"{mode}: "),
            task="depth",
            classes=self.args.classes,
            data=self.data,
            fraction=1.0,
            label_cache_path=self.native_cache_dir / f"{mode}.cache",
        )

    def _build_train_pipeline(self) -> None:
        self._pipeline_build_count += 1
        if self._pipeline_build_count != 1:
            raise RuntimeError(
                "training pipeline rebuild is forbidden; this indicates Ultralytics OOM auto-batch recovery"
            )
        super()._build_train_pipeline()
        failures = []
        if self.batch_size != MICRO_BATCH or self.args.batch != MICRO_BATCH:
            failures.append(f"batch={self.batch_size}/{self.args.batch}")
        if self.args.nbs != MICRO_NBS or self.accumulate != 1:
            failures.append(f"nbs/accumulate={self.args.nbs}/{self.accumulate}")
        if self.epochs != MICRO_EPOCHS:
            failures.append(f"epochs={self.epochs}")
        if self.args.time is not None:
            failures.append(f"time={self.args.time}")
        if self.args.patience != 0 or self.args.val is not False:
            failures.append(f"patience/val={self.args.patience}/{self.args.val}")
        if self.args.amp is not False or self.args.compile is not False:
            failures.append(f"amp/compile={self.args.amp}/{self.args.compile}")
        for name, loader in (("train", self.train_loader), ("val", self.test_loader)):
            if not isinstance(loader.dataset, NativeDepthDataset):
                failures.append(f"{name}-dataset={type(loader.dataset).__name__}")
            if len(loader.dataset) != 64 or loader.batch_size != MICRO_BATCH or len(loader) != UPDATES_PER_EPOCH:
                failures.append(
                    f"{name}=count{len(loader.dataset)}/batch{loader.batch_size}/batches{len(loader)}"
                )
            if loader.drop_last:
                failures.append(f"{name}-drop_last=true")
            if loader.dataset.augment is not False or loader.dataset.rect is not False:
                failures.append(f"{name}-augment/rect={loader.dataset.augment}/{loader.dataset.rect}")
        if failures:
            raise RuntimeError(f"frozen native training pipeline drift: {', '.join(failures)}")

    def optimizer_step(self) -> None:
        if self.loss is None or not bool(self.loss.detach().isfinite().all().item()):
            raise RuntimeError("non-finite Stage B loss is fatal before optimizer update")
        if self.ema is None:
            raise RuntimeError("EMA must exist before the first Stage B optimizer update")
        before = int(self.ema.updates)
        if before != self.optimizer_update_count:
            raise RuntimeError(
                f"optimizer/EMA counter drift before update: optimizer={self.optimizer_update_count} ema={before}"
            )
        super().optimizer_step()
        after = int(self.ema.updates)
        if after != before + 1:
            raise RuntimeError(f"EMA did not advance exactly once: before={before} after={after}")
        self.optimizer_update_count += 1
        if self.optimizer_update_count > TOTAL_UPDATES:
            raise RuntimeError(f"optimizer exceeded the exact {TOTAL_UPDATES}-update contract")

    def _handle_nan_recovery(self, epoch: int) -> bool:
        loss_finite = self.loss is None or bool(self.loss.detach().isfinite().all().item())
        fitness_finite = self.fitness is None or bool(np.isfinite(self.fitness))
        if not loss_finite or not fitness_finite:
            raise RuntimeError(
                "non-finite Stage B loss/fitness is fatal; automatic checkpoint recovery is forbidden: "
                f"epoch={epoch} loss_finite={loss_finite} fitness_finite={fitness_finite}"
            )
        return False

    def save_model(self) -> bool:
        expected_updates = (self.epoch + 1) * UPDATES_PER_EPOCH
        if self.optimizer_update_count != expected_updates or int(self.ema.updates) != expected_updates:
            raise RuntimeError(
                "epoch/update identity drift before checkpoint save: "
                f"epoch={self.epoch} expected={expected_updates} "
                f"optimizer={self.optimizer_update_count} ema={int(self.ema.updates)}"
            )
        saved = super().save_model()
        if expected_updates in SNAPSHOT_STEPS:
            target = self.snapshot_dir / f"step{expected_updates:04d}.pt"
            if target.exists():
                raise FileExistsError(f"refusing to overwrite exact-step snapshot: {target}")
            if not self.last.is_file():
                raise RuntimeError(f"last.pt is missing at exact update {expected_updates}: {self.last}")
            temporary = target.with_name(f".{target.name}.tmp")
            if temporary.exists():
                raise FileExistsError(f"stale snapshot temporary exists: {temporary}")
            shutil.copyfile(self.last, temporary)
            temporary.replace(target)
            record = {
                "step": expected_updates,
                "epoch_zero_based": self.epoch,
                "optimizer_updates": self.optimizer_update_count,
                "ema_updates": int(self.ema.updates),
                "path": str(target),
                "sha256": sha256_file(target),
            }
            self.snapshot_records.append(record)
        return saved

    def _assert_exact_completion(self) -> None:
        if self.optimizer_update_count != TOTAL_UPDATES or int(self.ema.updates) != TOTAL_UPDATES:
            raise RuntimeError(
                f"Stage B ended at optimizer/EMA {self.optimizer_update_count}/{int(self.ema.updates)}, "
                f"expected {TOTAL_UPDATES}/{TOTAL_UPDATES}"
            )
        if self.epoch != MICRO_EPOCHS - 1:
            raise RuntimeError(f"Stage B ended at zero-based epoch {self.epoch}, expected {MICRO_EPOCHS - 1}")
        actual = sorted(path.name for path in self.snapshot_dir.glob("step*.pt"))
        expected = _expected_snapshot_names()
        if actual != expected:
            raise RuntimeError(f"exact-step snapshot set mismatch: got={actual} expected={expected}")
        if len(self.snapshot_records) != len(SNAPSHOT_STEPS):
            raise RuntimeError(f"trainer recorded {len(self.snapshot_records)} snapshots, expected {len(SNAPSHOT_STEPS)}")
        _assert_identity_calibration(self.ema.ema, "final EMA")

    def final_eval(self) -> None:
        self._assert_exact_completion()
        DetectionTrainer.final_eval(self)
        self._assert_exact_completion()


def training_overrides(config: RunConfig, data_yaml: Path) -> dict[str, Any]:
    device = str(config.device).strip()
    if not device or "," in device:
        raise ValueError("Stage B requires one explicit device and forbids multi-device/DDP syntax")
    output = config.output_dir.resolve()
    return {
        "data": str(data_yaml.resolve()),
        "epochs": MICRO_EPOCHS,
        "batch": MICRO_BATCH,
        "nbs": MICRO_NBS,
        "imgsz": NATIVE_HW[1],
        "workers": 0,
        "device": device,
        "optimizer": "AdamW",
        "lr0": 1e-4,
        "momentum": 0.9,
        "weight_decay": 0.0,
        "lrf": 1.0,
        "warmup_epochs": 0.0,
        "warmup_bias_lr": 1e-4,
        "dlog": 1.0,
        "dgrad": 0.5,
        "dlam": 0.0,
        "amp": False,
        "compile": False,
        "seed": MICRO_SEED,
        "deterministic": True,
        "patience": 0,
        "time": None,
        "save": True,
        "save_period": -1,
        "val": False,
        "plots": False,
        "rect": False,
        "cache": False,
        "augment": False,
        "augmentations": [],
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.0,
        "bgr": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "multi_scale": 0.0,
        "close_mosaic": 0,
        "fraction": 1.0,
        "project": str(output),
        "name": "train",
        "exist_ok": True,
        "resume": False,
        "_native_cache_dir": str(output / "preparation" / "cache"),
        "_snapshot_dir": str(output / "snapshots"),
    }


def _save_identity_step0(yolo_model: Any, destination: Path) -> dict[str, Any]:
    import torch

    if destination.exists():
        raise FileExistsError(f"refusing to overwrite step0 checkpoint: {destination}")
    _assert_identity_calibration(yolo_model.model, "step0 live model")
    source = getattr(yolo_model, "ckpt", None)
    source = source if isinstance(source, dict) else {}
    torch_model = deepcopy(yolo_model.model).float().to("cpu")
    _assert_identity_calibration(torch_model, "step0 serialized model")
    payload = {
        "epoch": -1,
        "best_fitness": None,
        "model": torch_model,
        "ema": None,
        "updates": 0,
        "optimizer": None,
        "scaler": None,
        "train_args": deepcopy(getattr(torch_model, "args", {})),
        "train_metrics": {},
        "date": _utc_now(),
        "version": source.get("version"),
        "git": deepcopy(source.get("git")),
        "license": source.get("license", "AGPL-3.0 (https://ultralytics.com/license)"),
        "docs": source.get("docs", "https://docs.ultralytics.com"),
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    report = inspect_checkpoint(destination)
    if report["epoch"] != -1 or report["cal_a"] != 1.0 or report["cal_b"] != 0.0:
        raise RuntimeError(f"invalid identity step0 checkpoint: {report}")
    report["updates"] = 0
    report["ema_present"] = False
    report["optimizer_present"] = False
    return report


def _verify_snapshot_checkpoint(path: Path, step: int) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"snapshot root must be a mapping: {path}")
    updates = int(checkpoint.get("updates", -1))
    epoch = int(checkpoint.get("epoch", -2))
    expected_epoch = -1 if step == 0 else step // UPDATES_PER_EPOCH - 1
    if updates != step or epoch != expected_epoch:
        raise RuntimeError(
            f"snapshot step/epoch mismatch for {path.name}: updates={updates} epoch={epoch}, "
            f"expected {step}/{expected_epoch}"
        )
    report = inspect_checkpoint(path)
    if report["cal_a"] != 1.0 or report["cal_b"] != 0.0:
        raise RuntimeError(f"snapshot calibration is not identity for {path}: {report}")
    return {**report, "updates": updates, "expected_epoch_zero_based": expected_epoch}


def verify_prepared_output(output_dir: str | Path, *, rerun_loader_audit: bool = True) -> dict[str, Any]:
    root = Path(output_dir).resolve()
    preparation = root / "preparation"
    manifest_path = preparation / "preparation_manifest.json"
    subset_path = preparation / "subset_manifest.json"
    view_path = preparation / "mini_view_manifest.json"
    audit_path = preparation / "loader_audit.json"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "completed":
        raise ValueError(f"preparation is not completed: {manifest.get('status')!r}")
    for path, key in (
        (subset_path, "subset_manifest_sha256"),
        (view_path, "mini_view_manifest_sha256"),
        (audit_path, "loader_audit_sha256"),
    ):
        if not path.is_file() or sha256_file(path) != manifest.get("artifacts", {}).get(key):
            raise ValueError(f"prepared artifact hash mismatch: {path}")
    subset = _read_json(subset_path)
    view = _read_json(view_path)
    stored_audit = _read_json(audit_path)
    if subset.get("selected_count") != 64 or subset.get("selected_scene_counts") != SCENE_QUOTAS:
        raise ValueError("prepared temporal subset count/quota drift")
    if subset.get("source_data_yaml_sha256") != SOURCE_DATA_YAML_SHA256:
        raise ValueError("prepared source dataset YAML identity drift")
    if view.get("selected_count") != 64 or view.get("split_counts") != {"train": 64, "val": 64}:
        raise ValueError("prepared mini-view split count drift")
    data_yaml = Path(view["data_yaml"]).resolve()
    if data_yaml != root / "mini_view" / "data.yaml" or sha256_file(data_yaml) != view.get("data_yaml_sha256"):
        raise ValueError("prepared mini-view YAML path/hash drift")

    source_hash_cache: dict[Path, str] = {}
    memberships: dict[str, list[tuple[str, str]]] = {"train": [], "val": []}
    for entry in view.get("entries", []):
        split = entry.get("split")
        if split not in memberships:
            raise ValueError(f"invalid mini-view split in manifest: {split!r}")
        image_link = Path(entry["image_link"])
        depth_link = Path(entry["depth_link"])
        image_source = Path(entry["source_image"]).resolve()
        depth_source = Path(entry["source_depth"]).resolve()
        for link, source, hash_key in (
            (image_link, image_source, "image_sha256"),
            (depth_link, depth_source, "depth_sha256"),
        ):
            if not link.is_symlink() or link.resolve(strict=True) != source:
                raise ValueError(f"mini-view symlink provenance drift: {link} -> {source}")
            if source not in source_hash_cache:
                source_hash_cache[source] = sha256_file(source)
            actual_hash = source_hash_cache[source]
            if actual_hash != entry.get(hash_key):
                raise ValueError(f"mini-view source content hash drift: {source}")
        memberships[split].append((str(image_source), str(depth_source)))
    for split in memberships:
        memberships[split].sort()
        if len(memberships[split]) != 64 or len(set(memberships[split])) != 64:
            raise ValueError(f"prepared {split} membership is not 64 unique pairs")
    if memberships["train"] != memberships["val"]:
        raise ValueError("prepared train/val memberships no longer match")
    subset_membership = sorted(
        (
            str(Path(record["source_image"]).resolve()),
            str(Path(record["source_depth"]).resolve()),
        )
        for scene in subset.get("scenes", {}).values()
        for record in scene.get("bins", [])
    )
    if len(subset_membership) != 64 or len(set(subset_membership)) != 64:
        raise ValueError("prepared subset manifest is not 64 unique source pairs")
    if subset_membership != memberships["train"]:
        raise ValueError("prepared subset and mini-view memberships differ")
    if stored_audit.get("membership_sha256") != _membership_sha256(memberships["train"]):
        raise ValueError("stored loader-audit membership hash drift")

    fresh_audit = None
    if rerun_loader_audit:
        fresh_audit = audit_native_loaders(data_yaml, preparation / "cache")
        for split in ("train", "val"):
            fresh_audit["splits"][split].pop("label_cache_sha256", None)
            comparable = deepcopy(stored_audit["splits"][split])
            comparable.pop("label_cache_sha256", None)
            if fresh_audit["splits"][split] != comparable:
                raise ValueError(f"fresh native loader audit drift for {split}")
    return {
        "root": str(root),
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": sha256_file(data_yaml),
        "selection_sha256": subset["selection_sha256"],
        "membership_sha256": _membership_sha256(memberships["train"]),
        "loader_reaudited": rerun_loader_audit,
    }


def prepare_micro_overfit(config: PrepareConfig) -> dict[str, Any]:
    data = config.data.resolve()
    destination = config.output_dir.resolve()
    if not data.is_file():
        raise FileNotFoundError(f"missing frozen source dataset YAML: {data}")
    actual_yaml_sha = sha256_file(data)
    if actual_yaml_sha != SOURCE_DATA_YAML_SHA256:
        raise ValueError(f"source dataset YAML SHA mismatch: got {actual_yaml_sha}, expected {SOURCE_DATA_YAML_SHA256}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    preparation = destination / "preparation"
    preparation.mkdir()
    manifest_path = preparation / "preparation_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": _utc_now(),
        "mode": "preparation-only",
        "source_data_yaml": str(data),
        "source_data_yaml_sha256": actual_yaml_sha,
        "output_dir": str(destination),
    }
    _write_json(manifest_path, manifest)
    try:
        source_metadata = _verify_frozen_source_metadata(data)
        manifest["source_metadata"] = source_metadata
        _write_json(manifest_path, manifest)
        pairs, dataset_metadata = load_depth_pairs(data, "train")
        if len(pairs) != SOURCE_TRAIN_COUNT:
            raise ValueError(f"source train count is {len(pairs)}, expected {SOURCE_TRAIN_COUNT}")
        selected, subset = temporal_stratified_subset(
            pairs,
            SCENE_QUOTAS,
            expected_scene_counts=SOURCE_SCENE_COUNTS,
        )
        subset.update(
            {
                "source_data_yaml": str(data),
                "source_data_yaml_sha256": actual_yaml_sha,
                "source_dataset": dataset_metadata,
            }
        )
        subset_path = preparation / "subset_manifest.json"
        _write_json(subset_path, subset)
        view = build_symlink_mini_view(selected, destination / "mini_view")
        view_path = preparation / "mini_view_manifest.json"
        _write_json(view_path, view)
        audit = audit_native_loaders(view["data_yaml"], preparation / "cache")
        audit_path = preparation / "loader_audit.json"
        _write_json(audit_path, audit)
        manifest.update(
            {
                "status": "completed",
                "completed_at": _utc_now(),
                "selected_count": 64,
                "scene_quotas": SCENE_QUOTAS,
                "native_hw": list(NATIVE_HW),
                "batch": MICRO_BATCH,
                "artifacts": {
                    "subset_manifest": str(subset_path),
                    "subset_manifest_sha256": sha256_file(subset_path),
                    "mini_view_manifest": str(view_path),
                    "mini_view_manifest_sha256": sha256_file(view_path),
                    "loader_audit": str(audit_path),
                    "loader_audit_sha256": sha256_file(audit_path),
                    "data_yaml": view["data_yaml"],
                    "data_yaml_sha256": view["data_yaml_sha256"],
                },
            }
        )
        _write_json(manifest_path, manifest)
        verify_prepared_output(destination, rerun_loader_audit=True)
        return manifest
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "failed_at": _utc_now(),
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        )
        _write_json(manifest_path, manifest)
        raise


def _environment() -> dict[str, Any]:
    import torch
    import ultralytics

    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "ultralytics": ultralytics.__version__,
    }


def _curve_row(step: int, checkpoint: Path, report: dict[str, Any]) -> dict[str, Any]:
    diagnostics = report["diagnostics"]
    raw = diagnostics["raw_primary"]["pixel_pooled"]
    tails = diagnostics["prediction_distribution"]["tail_fractions"]
    distribution = diagnostics["prediction_distribution"]
    head = diagnostics["raw_logit_saturation"]["true_head_grid"]
    return {
        "step": step,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": report["checkpoint"]["sha256"],
        "image_count": diagnostics["raw_primary"]["image_count"],
        "pixel_count": diagnostics["raw_primary"]["pixel_count"],
        "epe_m": raw["epe_m"],
        "rmse_m": raw["rmse_m"],
        "scale_ratio": raw["scale_ratio"],
        "coverage": raw["coverage"],
        "invalid_nonfinite_count": distribution["invalid_nonfinite_count"],
        "invalid_nonpositive_count": distribution["invalid_nonpositive_count"],
        "pred_gt_8m_fraction": tails["gt_8m"],
        "pred_gt_20m_fraction": tails["gt_20m"],
        "pred_gt_100m_fraction": tails["gt_100m"],
        "true_head_total_count": head["total_count"],
        "true_head_finite_count": head["finite_count"],
        "true_head_ge_5_count": head["ge_5_count"],
        "true_head_ge_5_fraction": head["ge_5_fraction"],
    }


def evaluate_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_step = {int(row["step"]): row for row in rows}
    expected = {0, *SNAPSHOT_STEPS}
    if len(rows) != len(expected) or set(by_step) != expected:
        raise ValueError(f"raw metric curve step set mismatch: got={sorted(by_step)} expected={sorted(expected)}")
    numeric_fields = (
        "epe_m",
        "scale_ratio",
        "pred_gt_8m_fraction",
        "coverage",
        "invalid_nonfinite_count",
        "invalid_nonpositive_count",
        "true_head_total_count",
        "true_head_finite_count",
        "true_head_ge_5_count",
    )
    for step, row in by_step.items():
        for field in numeric_fields:
            try:
                value = float(row[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"raw metric curve step {step} has invalid {field}") from exc
            if not math.isfinite(value):
                raise ValueError(f"raw metric curve step {step} has non-finite {field}")
        if float(row["epe_m"]) < 0 or float(row["scale_ratio"]) <= 0:
            raise ValueError(f"raw metric curve step {step} has invalid EPE/scale")
        if not 0.0 <= float(row["pred_gt_8m_fraction"]) <= 1.0:
            raise ValueError(f"raw metric curve step {step} has invalid pred>8m fraction")
        if not 0.0 <= float(row["coverage"]) <= 1.0:
            raise ValueError(f"raw metric curve step {step} has invalid coverage")
    final = by_step[TOTAL_UPDATES]
    trend_steps = (1600, 1800, 2000)
    trend_counts = [int(by_step[step]["true_head_ge_5_count"]) for step in trend_steps]
    trend_totals = [int(by_step[step]["true_head_total_count"]) for step in trend_steps]
    trend_finite = [int(by_step[step]["true_head_finite_count"]) for step in trend_steps]
    if len(set(trend_totals)) != 1 or trend_totals[0] <= 0:
        raise ValueError(f"true-head saturation denominators differ across trend steps: {trend_totals}")
    if trend_finite != trend_totals:
        raise ValueError(f"true-head grids contain non-finite logits across trend steps: {trend_finite}/{trend_totals}")
    if any(count < 0 or count > total for count, total in zip(trend_counts, trend_totals)):
        raise ValueError(f"invalid true-head saturation counts: {trend_counts}/{trend_totals}")
    checks = {
        "raw_epe_le_0p10m": float(final["epe_m"]) <= FINAL_EPE_MAX_M,
        "scale_ratio_0p98_to_1p02": FINAL_SCALE_RATIO_RANGE[0]
        <= float(final["scale_ratio"])
        <= FINAL_SCALE_RATIO_RANGE[1],
        "pred_gt_8m_lt_0p1pct": float(final["pred_gt_8m_fraction"])
        < FINAL_PRED_GT_8M_MAX_FRACTION,
        "finite_positive_coverage_100pct": float(final["coverage"]) == FINAL_COVERAGE,
        "invalid_nonfinite_count_zero": int(final["invalid_nonfinite_count"]) == 0,
        "invalid_nonpositive_count_zero": int(final["invalid_nonpositive_count"]) == 0,
        "true_head_ge_5_non_increasing_1600_1800_2000": all(
            earlier >= later for earlier, later in zip(trend_counts, trend_counts[1:])
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "epe_max_m": FINAL_EPE_MAX_M,
            "scale_ratio": list(FINAL_SCALE_RATIO_RANGE),
            "pred_gt_8m_max_exclusive_fraction": FINAL_PRED_GT_8M_MAX_FRACTION,
            "coverage": FINAL_COVERAGE,
            "saturation_trend_steps": list(trend_steps),
        },
        "final": dict(final),
        "saturation_trend": [
            {"step": step, "true_head_ge_5_count": count}
            for step, count in zip(trend_steps, trend_counts)
        ],
    }


def run_micro_overfit(
    config: RunConfig,
    *,
    yolo_factory: Callable[[str], Any] | None = None,
    diagnostics_runner: Callable[..., dict[str, Any]] = run_diagnostics,
    environment_reader: Callable[[], dict[str, Any]] = _environment,
) -> dict[str, Any]:
    destination = config.output_dir.resolve()
    prepared = verify_prepared_output(destination, rerun_loader_audit=True)
    model_path = config.model.resolve()
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"official source model must be an existing .pt: {model_path}")
    model_sha = sha256_file(model_path)
    if model_sha != OFFICIAL_PT_SHA256:
        raise ValueError(f"official checkpoint SHA mismatch: got {model_sha}, expected {OFFICIAL_PT_SHA256}")
    manifest_path = destination / "run_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"production run already exists or failed here: {manifest_path}")
    train_dir = destination / "train"
    snapshot_dir = destination / "snapshots"
    diagnostics_root = destination / "diagnostics"
    for path in (train_dir, snapshot_dir, diagnostics_root):
        if path.exists():
            raise FileExistsError(f"production path must be fresh: {path}")
    snapshot_dir.mkdir()
    overrides = training_overrides(config, Path(prepared["data_yaml"]))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": _utc_now(),
        "mode": "production-run",
        "source_checkpoint": {"path": str(model_path), "sha256": model_sha},
        "prepared": prepared,
        "training_contract": {
            "native_hw": list(NATIVE_HW),
            "rows": 64,
            "batch": MICRO_BATCH,
            "batches_per_epoch": UPDATES_PER_EPOCH,
            "nbs": MICRO_NBS,
            "accumulate": 1,
            "epochs": MICRO_EPOCHS,
            "optimizer_updates": TOTAL_UPDATES,
            "ema_updates": TOTAL_UPDATES,
            "snapshot_steps": list(SNAPSHOT_STEPS),
            "automatic_calibration": False,
            "oom_auto_batch": False,
            "nan_recovery": False,
        },
        "effective_overrides": overrides,
        "environment": environment_reader(),
    }
    _write_json(manifest_path, manifest)
    try:
        if yolo_factory is None:
            from ultralytics import YOLO

            yolo_factory = YOLO
        model = yolo_factory(str(model_path))
        if getattr(model, "task", None) != "depth":
            raise ValueError(f"official checkpoint task must be depth, got {getattr(model, 'task', None)!r}")
        calibration_reset = _reset_depth_calibration_for_training(model)
        step0 = _save_identity_step0(model, snapshot_dir / "step0000.pt")
        manifest["calibration_reset"] = calibration_reset
        manifest["step0"] = step0
        _write_json(manifest_path, manifest)

        model.train(trainer=NativeDepthTrainer, **overrides)
        trainer = getattr(model, "trainer", None)
        if not isinstance(trainer, NativeDepthTrainer):
            raise RuntimeError(f"YOLO did not retain NativeDepthTrainer: {type(trainer).__name__}")
        if Path(trainer.save_dir).resolve() != train_dir:
            raise RuntimeError(f"Ultralytics wrote unexpected train directory {trainer.save_dir}, expected {train_dir}")
        trainer._assert_exact_completion()

        checkpoints = []
        for step in (0, *SNAPSHOT_STEPS):
            checkpoint = snapshot_dir / f"step{step:04d}.pt"
            checkpoints.append(_verify_snapshot_checkpoint(checkpoint, step))
        diagnostics_root.mkdir()
        rows = []
        data_yaml = Path(prepared["data_yaml"])
        for step in (0, *SNAPSHOT_STEPS):
            checkpoint = snapshot_dir / f"step{step:04d}.pt"
            report = diagnostics_runner(
                checkpoint,
                data_yaml,
                diagnostics_root / f"step{step:04d}",
                split="train",
                surface_name="native",
                calibration_mode="identity",
                device=str(config.device),
                batch=MICRO_BATCH,
                subset_count=None,
                quantile_capacity=DEFAULT_QUANTILE_CAPACITY,
                expected_data_yaml_sha256=prepared["data_yaml_sha256"],
                expected_source_count=64,
            )
            rows.append(_curve_row(step, checkpoint, report))
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except (ImportError, RuntimeError):
                pass
        curve_json = destination / "raw_metric_curve.json"
        _write_json(curve_json, {"schema_version": 1, "protocol": "Stage A raw/native/identity", "rows": rows})
        curve_csv = destination / "raw_metric_curve.csv"
        with curve_csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        gate = evaluate_gate(rows)
        gate_path = destination / "gate.json"
        _write_json(gate_path, gate)
        manifest.update(
            {
                "status": "completed",
                "completed_at": _utc_now(),
                "trainer": {
                    "epoch_zero_based": trainer.epoch,
                    "pipeline_build_count": trainer._pipeline_build_count,
                    "optimizer_updates": trainer.optimizer_update_count,
                    "ema_updates": int(trainer.ema.updates),
                    "snapshot_records": trainer.snapshot_records,
                },
                "checkpoints": checkpoints,
                "artifacts": {
                    "raw_metric_curve_json": str(curve_json),
                    "raw_metric_curve_json_sha256": sha256_file(curve_json),
                    "raw_metric_curve_csv": str(curve_csv),
                    "raw_metric_curve_csv_sha256": sha256_file(curve_csv),
                    "gate_json": str(gate_path),
                    "gate_json_sha256": sha256_file(gate_path),
                },
                "gate": gate,
            }
        )
        _write_json(manifest_path, manifest)
        return manifest
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "failed_at": _utc_now(),
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        )
        _write_json(manifest_path, manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare or run the frozen Stage-B 64-frame native YOLO26-Depth micro-overfit gate."
    )
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output root for prepare; prepared root for run.")
    parser.add_argument("--data", type=Path, help="Frozen front-only DiscoverMonoDepth YAML (prepare only).")
    parser.add_argument("--model", type=Path, help="Official yolo26n-depth.pt (run only).")
    parser.add_argument("--device", help="One explicit Ultralytics device such as 0 (run only).")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        if args.data is None:
            parser.error("--mode prepare requires --data")
        if args.model is not None or args.device is not None:
            parser.error("--mode prepare forbids --model and --device")
        result = prepare_micro_overfit(PrepareConfig(data=args.data, output_dir=args.output_dir))
    else:
        if args.model is None or args.device is None:
            parser.error("--mode run requires --model and --device")
        if args.data is not None:
            parser.error("--mode run forbids --data; it uses the verified prepared mini-view")
        result = run_micro_overfit(RunConfig(model=args.model, output_dir=args.output_dir, device=args.device))
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    if args.mode == "run" and not result.get("gate", {}).get("passed", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
