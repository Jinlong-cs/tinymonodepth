from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import inspect
import json
import math
import platform
import re
import sys
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from ultralytics.models.yolo.depth.train import DepthTrainer
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .checkpoint import inspect_checkpoint
from .diagnostics import DEFAULT_QUANTILE_CAPACITY, run_diagnostics
from .evaluation import DepthPair, load_depth_pairs
from .hashing import sha256_file
from .micro_overfit import (
    NATIVE_HW,
    NativeDepthDataset,
    _assert_identity_calibration,
    _reset_depth_calibration_for_training,
    _resolved_membership,
    _save_identity_step0,
    _verify_frozen_source_metadata,
)

STAGE_C_EPOCHS = 5
STAGE_C_BATCH = 8
STAGE_C_NBS = 8
STAGE_C_SEED = 42
STAGE_C_LANES = ("control", "clamp-ste")

SOURCE_DATA_YAML_SHA256 = "e57efef42c12b68bce6f30c8cdf20198607575f9bbd7c9f574993fcdf0bad6a8"
SOURCE_TRAIN_LIST_SHA256 = "ab6d766b9e5a5a9a28baeb611efecab5da8e4d34fe50887021f33bce83a6e7ab"
SOURCE_VAL_LIST_SHA256 = "0822238ce5528e201336aa8e2064c3e89451f645723a84de6b7b63c013775549"
SOURCE_DATASET_IDENTITY_SHA256 = "4a235a90689dabc6a32df8335c3cc2ec6ba3d65bfd83d6322794840ca12980cc"
OFFICIAL_PT_SHA256 = "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9"
UPSTREAM_DEPTH_FORWARD_SHA256 = "300a98f15f4a75c167be9f3489f3a09b412ee674346fb1986306dfdc8140f659"

SOURCE_COUNTS = {"train": 2903, "val": 768}
SOURCE_SCENE_COUNTS = {
    "train": {
        "corridor_newrig_20260824_142655": 1188,
        "floor19_2_front_train": 1193,
        "office_newrig_20260824_143550": 522,
    },
    "val": {
        "floor19_2_front_val": 122,
        "lab_dynamic_newrig_20260824_143722": 646,
    },
}

# Frozen Stage-A official-stored/native/val768 raw reference.
BASELINE = {
    "config": "official-stored",
    "surface": "native",
    "split": "val",
    "checkpoint_sha256": OFFICIAL_PT_SHA256,
    "epe_m": 1.8306459248059517,
    "rmse_m": 2.4255520495389113,
}
FIVE_EPOCH_EPE_IMPROVEMENT_MIN = 0.10
FIVE_EPOCH_RMSE_IMPROVEMENT_MIN = 0.30


@dataclass(frozen=True)
class RunConfig:
    model: Path
    data: Path
    output_dir: Path
    device: str
    lane: str
    source_commit: str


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


def source_code_identity(source_commit: str) -> dict[str, Any]:
    """Record the immutable local commit plus the exact files copied to the execution host."""
    if re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise ValueError("Stage C --source-commit must be a full lowercase 40-hex Git commit")
    root = Path(__file__).resolve().parents[1]
    relative_paths = ("run_stage_c.py", "tinymonodepth/stage_c.py", "tests/test_stage_c.py")
    files = {}
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Stage C source identity file is missing: {path}")
        files[relative] = sha256_file(path)
    return {"commit": source_commit, "root": str(root), "files": files}


def _membership_sha256(membership: Sequence[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for image, depth in sorted(membership):
        digest.update(f"{image}\0{depth}\n".encode())
    return digest.hexdigest()


def _read_non_comment_rows(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _audit_pair_structure(pair: DepthPair) -> tuple[str, str]:
    """Read only headers needed to prove native geometry before Ultralytics sees the source."""
    image = pair.image.resolve(strict=True)
    depth = pair.depth.resolve(strict=True)
    if image.stem != depth.stem:
        raise ValueError(f"image/depth stem mismatch: {image.name} vs {depth.name}")
    if image.suffix.lower() not in {".jpg", ".jpeg"} or depth.suffix.lower() != ".npy":
        raise ValueError(f"unexpected native pair suffixes: {image} / {depth}")
    image_before = image.stat()
    with image.open("rb") as handle:
        handle.seek(-2, 2)
        if handle.read(2) != b"\xff\xd9":
            raise ValueError(f"JPEG lacks EOI marker and could trigger an in-place repair: {image}")
    with Image.open(image) as opened:
        if opened.format != "JPEG" or opened.size != (NATIVE_HW[1], NATIVE_HW[0]):
            raise ValueError(f"source image geometry drift: {opened.format} {opened.size} at {image}")
    image_after = image.stat()
    if (image_before.st_size, image_before.st_mtime_ns) != (image_after.st_size, image_after.st_mtime_ns):
        raise RuntimeError(f"source image changed during read-only audit: {image}")
    depth_before = depth.stat()
    loaded = np.load(depth, mmap_mode="r", allow_pickle=False)
    if loaded.ndim != 2 or tuple(loaded.shape) != NATIVE_HW or loaded.dtype.kind != "f":
        raise ValueError(f"source depth geometry/dtype drift: shape={loaded.shape} dtype={loaded.dtype} at {depth}")
    del loaded
    depth_after = depth.stat()
    if (depth_before.st_size, depth_before.st_mtime_ns) != (depth_after.st_size, depth_after.st_mtime_ns):
        raise RuntimeError(f"source depth changed during read-only audit: {depth}")
    return str(image), str(depth)


def audit_frozen_front_source(data_yaml: str | Path) -> dict[str, Any]:
    """Freeze full train/val membership without opening the untouched front test split."""
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file() or sha256_file(yaml_path) != SOURCE_DATA_YAML_SHA256:
        raise ValueError(f"Stage C source YAML identity drift: {yaml_path}")
    source_metadata = _verify_frozen_source_metadata(yaml_path)
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("camera_scope") != "front-only":
        raise ValueError("Stage C requires the frozen front-only dataset YAML")
    root_value = payload.get("path")
    root = Path(root_value) if root_value else yaml_path.parent
    root = (root if root.is_absolute() else yaml_path.parent / root).resolve()
    domain_manifest = json.loads((root / "domain_views_manifest.json").read_text(encoding="utf-8"))
    if domain_manifest.get("dataset", {}).get("identity_sha256") != SOURCE_DATASET_IDENTITY_SHA256:
        raise ValueError("Stage C dataset identity drift")

    reports: dict[str, Any] = {}
    memberships: dict[str, list[tuple[str, str]]] = {}
    expected_hashes = {"train": SOURCE_TRAIN_LIST_SHA256, "val": SOURCE_VAL_LIST_SHA256}
    for split in ("train", "val"):
        entries = payload.get(split)
        entries = entries if isinstance(entries, list) else [entries]
        if len(entries) != 1 or not isinstance(entries[0], str):
            raise ValueError(f"Stage C requires exactly one front {split} list")
        list_path = Path(entries[0])
        list_path = (list_path if list_path.is_absolute() else root / list_path).resolve()
        expected_path = (root / "views" / "front" / f"{split}.txt").resolve()
        if list_path != expected_path or not list_path.is_file():
            raise ValueError(f"front {split} list path drift: got {list_path}, expected {expected_path}")
        if sha256_file(list_path) != expected_hashes[split]:
            raise ValueError(f"front {split} list SHA drift: {list_path}")
        rows = _read_non_comment_rows(list_path)
        if len(rows) != SOURCE_COUNTS[split] or len(set(rows)) != SOURCE_COUNTS[split]:
            raise ValueError(f"front {split} row count/uniqueness drift")
        pairs, metadata = load_depth_pairs(yaml_path, split)
        if len(pairs) != SOURCE_COUNTS[split]:
            raise ValueError(f"resolved front {split} count is {len(pairs)}, expected {SOURCE_COUNTS[split]}")
        scene_counts = dict(sorted(Counter(pair.scene for pair in pairs).items()))
        if scene_counts != SOURCE_SCENE_COUNTS[split]:
            raise ValueError(f"front {split} scene-count drift: {scene_counts}")
        membership = [_audit_pair_structure(pair) for pair in pairs]
        if len(set(membership)) != SOURCE_COUNTS[split]:
            raise ValueError(f"resolved front {split} membership is not unique")
        memberships[split] = sorted(membership)
        reports[split] = {
            "count": len(membership),
            "list": str(list_path),
            "list_sha256": expected_hashes[split],
            "membership_sha256": _membership_sha256(membership),
            "scene_counts": scene_counts,
            "dataset": metadata,
        }
    train_images = {image for image, _depth in memberships["train"]}
    val_images = {image for image, _depth in memberships["val"]}
    train_depth = {depth for _image, depth in memberships["train"]}
    val_depth = {depth for _image, depth in memberships["val"]}
    if train_images & val_images or train_depth & val_depth:
        raise ValueError("front train/val overlap is non-zero")
    return {
        "schema_version": 1,
        "data_yaml": str(yaml_path),
        "data_yaml_sha256": SOURCE_DATA_YAML_SHA256,
        "dataset_identity_sha256": SOURCE_DATASET_IDENTITY_SHA256,
        "source_metadata": source_metadata,
        "test_split_opened": False,
        "splits": reports,
        "train_val_overlap": 0,
    }


class _StraightThroughClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        del ctx
        return value.clamp(-4.0, 5.0)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        del ctx
        return (gradient,)


def straight_through_clamp(value: torch.Tensor) -> torch.Tensor:
    """Use the official hard-clamp values and an identity backward path."""
    return _StraightThroughClamp.apply(value)


def _depth_forward_clamp_ste(self: Any, x: list[torch.Tensor]) -> dict[str, torch.Tensor] | torch.Tensor:
    """Ultralytics 8.4.130 Depth.forward with only clamp backward changed."""
    feats = [self.proj[i](x[i]) for i in range(self.nl)]
    out = feats[-1]
    for i in range(self.nl - 2, -1, -1):
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
        out = out + feats[i]
        out = self.refine[i](out)
    out = self.head(out)
    depth = torch.exp(straight_through_clamp(out))
    if self.training:
        return {"depth": depth}
    depth = depth.pow(self.cal_a) * self.cal_b.exp()
    if self.export:
        depth = F.interpolate(depth, scale_factor=4.0, mode="bilinear", align_corners=False)
    return depth


def _upstream_depth_forward_sha256() -> str:
    from ultralytics.nn.modules.head import Depth

    return hashlib.sha256(inspect.getsource(Depth.forward).encode()).hexdigest()


@contextmanager
def depth_forward_lane(lane: str) -> Iterator[dict[str, Any]]:
    """Temporarily select one Stage-C backward rule and always restore the vendor class."""
    from ultralytics.nn.modules.head import Depth

    if lane not in STAGE_C_LANES:
        raise ValueError(f"unsupported Stage C lane: {lane}")
    source_sha = _upstream_depth_forward_sha256()
    if source_sha != UPSTREAM_DEPTH_FORWARD_SHA256:
        raise RuntimeError(
            f"Ultralytics Depth.forward source drift: got {source_sha}, expected {UPSTREAM_DEPTH_FORWARD_SHA256}"
        )
    original = Depth.forward
    patched = lane == "clamp-ste"
    if patched:
        Depth.forward = _depth_forward_clamp_ste
    try:
        yield {
            "lane": lane,
            "patched": patched,
            "upstream_forward_sha256": source_sha,
            "forward_semantics": "hard clamp [-4,5] then exp",
            "backward_semantics": "identity through clamp" if patched else "official hard-clamp gradient",
        }
    finally:
        Depth.forward = original


def verify_forward_and_gradient_contract(head: torch.nn.Module) -> dict[str, Any]:
    """Prove the candidate changes backward only on the loaded official head."""
    from ultralytics.nn.modules.head import Depth

    if not isinstance(head, Depth):
        raise TypeError(f"expected an Ultralytics Depth head, got {type(head).__name__}")
    original_training = head.training
    original_export = bool(head.export)
    device = next(head.parameters()).device
    dtype = next(head.parameters()).dtype
    generator = torch.Generator(device=device.type).manual_seed(20260828)
    base_h, base_w = NATIVE_HW[0] // 8, NATIVE_HW[1] // 8
    features = []
    for index, projection in enumerate(head.proj):
        in_channels = int(projection.conv.in_channels)
        features.append(
            torch.randn(
                (1, in_channels, base_h // (2**index), base_w // (2**index)),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        )
    comparisons = {}
    try:
        for mode in ("train", "eval"):
            head.train(mode == "train")
            head.export = False
            with torch.no_grad():
                reference = head([feature.clone() for feature in features])
            with depth_forward_lane("clamp-ste"):
                with torch.no_grad():
                    candidate = head([feature.clone() for feature in features])
            reference_tensor = reference["depth"] if isinstance(reference, dict) else reference
            candidate_tensor = candidate["depth"] if isinstance(candidate, dict) else candidate
            comparisons[mode] = {
                "torch_equal": bool(torch.equal(reference_tensor, candidate_tensor)),
                "max_abs_diff": float((reference_tensor - candidate_tensor).abs().max().item()),
                "shape": list(reference_tensor.shape),
            }
            if not comparisons[mode]["torch_equal"]:
                raise RuntimeError(f"clamp-STE {mode} forward is not bitwise equal to the official head")
    finally:
        head.train(original_training)
        head.export = original_export

    official_probe = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    official_probe.clamp(-4.0, 5.0).sum().backward()
    official_gradient = official_probe.grad.detach().tolist()
    ste_probe = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    straight_through_clamp(ste_probe).sum().backward()
    ste_gradient = ste_probe.grad.detach().tolist()
    if ste_gradient != [1.0, 1.0, 1.0] or official_gradient == ste_gradient:
        raise RuntimeError(f"invalid clamp gradient probe: official={official_gradient} ste={ste_gradient}")
    return {
        "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
        "comparisons": comparisons,
        "gradient_probe_inputs": [-5.0, 0.0, 6.0],
        "official_gradient": official_gradient,
        "straight_through_gradient": ste_gradient,
    }


class StageCTrainer(DepthTrainer):
    """Five-epoch native trainer with exact update and recovery fail-closed checks."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None) -> None:
        custom = dict(overrides or {})
        try:
            self.stage_c_cache_dir = Path(custom.pop("_stage_c_cache_dir")).resolve()
            self.expected_membership = dict(custom.pop("_stage_c_membership"))
            self.stage_c_lane = str(custom.pop("_stage_c_lane"))
        except KeyError as exc:
            raise ValueError(f"StageCTrainer is missing private override {exc.args[0]}") from exc
        self._pipeline_build_count = 0
        self.optimizer_update_count = 0
        self.epoch_records: list[dict[str, Any]] = []
        self.loader_audit: dict[str, Any] = {}
        super().__init__(cfg=cfg, overrides=custom, _callbacks=_callbacks)
        if self.ddp:
            raise ValueError("Stage C requires one process and forbids DDP")
        if self.stage_c_lane not in STAGE_C_LANES:
            raise ValueError(f"invalid Stage C trainer lane: {self.stage_c_lane}")
        self.stage_c_cache_dir.mkdir(parents=True, exist_ok=True)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        if mode not in {"train", "val"}:
            raise ValueError(f"unsupported Stage C dataset mode: {mode}")
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return NativeDepthDataset(
            img_path=img_path,
            imgsz=NATIVE_HW[1],
            batch_size=batch or STAGE_C_BATCH,
            augment=False,
            hyp=copy(self.args),
            rect=False,
            cache=False,
            single_cls=False,
            stride=stride,
            pad=0.0,
            prefix=colorstr(f"stage-c-{mode}: "),
            task="depth",
            classes=self.args.classes,
            data=self.data,
            fraction=1.0,
            label_cache_path=self.stage_c_cache_dir / f"{mode}.cache",
        )

    def _build_train_pipeline(self) -> None:
        self._pipeline_build_count += 1
        if self._pipeline_build_count != 1:
            raise RuntimeError("Stage C forbids pipeline rebuild and OOM auto-batch recovery")
        super()._build_train_pipeline()
        failures = []
        if self.batch_size != STAGE_C_BATCH or self.args.batch != STAGE_C_BATCH:
            failures.append(f"batch={self.batch_size}/{self.args.batch}")
        if self.args.nbs != STAGE_C_NBS or self.accumulate != 1:
            failures.append(f"nbs/accumulate={self.args.nbs}/{self.accumulate}")
        if self.epochs != STAGE_C_EPOCHS or self.args.time is not None:
            failures.append(f"epochs/time={self.epochs}/{self.args.time}")
        if self.args.amp is not False or self.args.compile is not False:
            failures.append(f"amp/compile={self.args.amp}/{self.args.compile}")
        for split, loader in (("train", self.train_loader), ("val", self.test_loader)):
            expected_count = SOURCE_COUNTS[split]
            expected_batches = math.ceil(expected_count / STAGE_C_BATCH)
            if not isinstance(loader.dataset, NativeDepthDataset):
                failures.append(f"{split}-dataset={type(loader.dataset).__name__}")
                continue
            membership = _resolved_membership(loader.dataset)
            membership_sha = _membership_sha256(membership)
            cache_path = self.stage_c_cache_dir / f"{split}.cache"
            self.loader_audit[split] = {
                "count": len(loader.dataset),
                "batch": loader.batch_size,
                "batches": len(loader),
                "drop_last": loader.drop_last,
                "augment": loader.dataset.augment,
                "rect": loader.dataset.rect,
                "membership_sha256": membership_sha,
                "label_cache": str(cache_path),
                "label_cache_sha256": sha256_file(cache_path) if cache_path.is_file() else None,
            }
            if len(loader.dataset) != expected_count or loader.batch_size != STAGE_C_BATCH:
                failures.append(f"{split}=count{len(loader.dataset)}/batch{loader.batch_size}")
            if len(loader) != expected_batches or loader.drop_last:
                failures.append(f"{split}=batches{len(loader)}/drop_last{loader.drop_last}")
            if loader.dataset.augment is not False or loader.dataset.rect is not False:
                failures.append(f"{split}-augment/rect={loader.dataset.augment}/{loader.dataset.rect}")
            if membership_sha != self.expected_membership.get(split):
                failures.append(f"{split}-membership={membership_sha}")
            if not cache_path.is_file():
                failures.append(f"{split}-cache-missing")
        if failures:
            raise RuntimeError(f"frozen Stage C pipeline drift: {', '.join(failures)}")

    def optimizer_step(self) -> None:
        if self.loss is None or not bool(self.loss.detach().isfinite().all().item()):
            raise RuntimeError("non-finite Stage C loss is fatal")
        if self.ema is None:
            raise RuntimeError("Stage C EMA is missing")
        before = int(self.ema.updates)
        if before != self.optimizer_update_count:
            raise RuntimeError(f"optimizer/EMA drift before update: {self.optimizer_update_count}/{before}")
        super().optimizer_step()
        after = int(self.ema.updates)
        if after != before + 1:
            raise RuntimeError(f"EMA did not advance exactly once: {before}->{after}")
        self.optimizer_update_count += 1

    def _handle_nan_recovery(self, epoch: int) -> bool:
        loss_finite = self.loss is None or bool(self.loss.detach().isfinite().all().item())
        fitness_finite = self.fitness is None or bool(np.isfinite(self.fitness))
        if not loss_finite or not fitness_finite:
            raise RuntimeError(
                "non-finite Stage C loss/fitness is fatal; recovery is forbidden: "
                f"epoch={epoch} loss_finite={loss_finite} fitness_finite={fitness_finite}"
            )
        return False

    def save_model(self) -> bool:
        updates_per_epoch = math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH)
        expected_updates = (self.epoch + 1) * updates_per_epoch
        if self.optimizer_update_count != expected_updates or int(self.ema.updates) != expected_updates:
            raise RuntimeError(
                f"Stage C epoch/update drift: epoch={self.epoch} expected={expected_updates} "
                f"optimizer={self.optimizer_update_count} ema={int(self.ema.updates)}"
            )
        saved = super().save_model()
        epoch_path = self.wdir / f"epoch{self.epoch}.pt"
        if not epoch_path.is_file():
            raise RuntimeError(f"Stage C epoch checkpoint is missing: {epoch_path}")
        self.epoch_records.append(
            {
                "epoch_zero_based": self.epoch,
                "optimizer_updates": self.optimizer_update_count,
                "ema_updates": int(self.ema.updates),
                "path": str(epoch_path),
                "sha256": sha256_file(epoch_path),
            }
        )
        return saved

    def _assert_exact_completion(self) -> None:
        updates_per_epoch = math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH)
        expected_updates = STAGE_C_EPOCHS * updates_per_epoch
        if self.optimizer_update_count != expected_updates or int(self.ema.updates) != expected_updates:
            raise RuntimeError(
                f"Stage C ended at optimizer/EMA {self.optimizer_update_count}/{int(self.ema.updates)}, "
                f"expected {expected_updates}/{expected_updates}"
            )
        if self.epoch != STAGE_C_EPOCHS - 1:
            raise RuntimeError(f"Stage C ended at epoch {self.epoch}, expected {STAGE_C_EPOCHS - 1}")
        expected_names = [f"epoch{epoch}.pt" for epoch in range(STAGE_C_EPOCHS)]
        actual_names = sorted(
            (path.name for path in self.wdir.glob("epoch*.pt")),
            key=lambda name: int(name.removeprefix("epoch").removesuffix(".pt")),
        )
        if actual_names != expected_names or len(self.epoch_records) != STAGE_C_EPOCHS:
            raise RuntimeError(f"Stage C epoch checkpoint set drift: {actual_names}")
        _assert_identity_calibration(self.ema.ema, "Stage C final EMA")

    def final_eval(self) -> None:
        self._assert_exact_completion()
        DetectionTrainer.final_eval(self)
        self._assert_exact_completion()


def training_overrides(config: RunConfig, source_audit: Mapping[str, Any]) -> dict[str, Any]:
    device = str(config.device).strip()
    if not device or "," in device:
        raise ValueError("Stage C requires one explicit device and forbids DDP syntax")
    if config.lane not in STAGE_C_LANES:
        raise ValueError(f"unsupported Stage C lane: {config.lane}")
    output = config.output_dir.resolve()
    memberships = {
        split: source_audit["splits"][split]["membership_sha256"] for split in ("train", "val")
    }
    return {
        "data": str(config.data.resolve()),
        "epochs": STAGE_C_EPOCHS,
        "batch": STAGE_C_BATCH,
        "nbs": STAGE_C_NBS,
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
        "seed": STAGE_C_SEED,
        "deterministic": True,
        "patience": 0,
        "time": None,
        "save": True,
        "save_period": 1,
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
        "_stage_c_cache_dir": str(output / "cache"),
        "_stage_c_membership": memberships,
        "_stage_c_lane": config.lane,
    }


def _environment() -> dict[str, Any]:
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


def _verify_epoch_checkpoint(path: Path, epoch: int, updates_per_epoch: int) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Stage C checkpoint root must be a mapping: {path}")
    expected_updates = (epoch + 1) * updates_per_epoch
    if int(checkpoint.get("epoch", -1)) != epoch or int(checkpoint.get("updates", -1)) != expected_updates:
        raise RuntimeError(f"Stage C checkpoint epoch/update drift: {path}")
    if checkpoint.get("optimizer") is None or checkpoint.get("ema") is None:
        raise RuntimeError(f"Stage C checkpoint lacks optimizer/EMA state: {path}")
    from ultralytics.nn.modules.head import Depth

    heads = [module for module in checkpoint["ema"].modules() if isinstance(module, Depth)]
    if len(heads) != 1 or "forward" in vars(heads[0]):
        raise RuntimeError(f"Stage C checkpoint persisted a dynamic forward patch: {path}")
    report = inspect_checkpoint(path)
    if report["cal_a"] != 1.0 or report["cal_b"] != 0.0:
        raise RuntimeError(f"Stage C checkpoint calibration drift: {path}")
    return {**report, "updates": expected_updates, "expected_epoch_zero_based": epoch}


def _curve_row(epoch: int, updates: int, checkpoint: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    diagnostics = report["diagnostics"]
    raw = diagnostics["raw_primary"]["pixel_pooled"]
    distribution = diagnostics["prediction_distribution"]
    tails = distribution["tail_fractions"]
    head = diagnostics["raw_logit_saturation"]["true_head_grid"]
    border32 = diagnostics["border_error"]["cumulative"]["within_32_px"]
    scenes = {}
    for scene_name, scene_report in sorted(report["per_scene"].items()):
        scene_raw = scene_report["raw_primary"]["pixel_pooled"]
        scene_tails = scene_report["prediction_distribution"]["tail_fractions"]
        scene_head = scene_report["raw_logit_saturation"]["true_head_grid"]
        scenes[scene_name] = {
            "image_count": scene_report["raw_primary"]["image_count"],
            "epe_m": scene_raw["epe_m"],
            "rmse_m": scene_raw["rmse_m"],
            "scale_ratio": scene_raw["scale_ratio"],
            "pred_gt_8m_fraction": scene_tails["gt_8m"],
            "true_head_ge_5_count": scene_head["ge_5_count"],
            "true_head_total_count": scene_head["total_count"],
        }
    return {
        "epoch": epoch,
        "optimizer_updates": updates,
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
        "true_head_ge_5_count": head["ge_5_count"],
        "true_head_total_count": head["total_count"],
        "true_head_ge_5_fraction": head["ge_5_fraction"],
        "border32_sae_contribution": border32["sae_contribution"],
        "border32_sse_contribution": border32["sse_contribution"],
        "per_scene": scenes,
    }


def evaluate_five_epoch_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_epoch = {int(row["epoch"]): row for row in rows}
    expected_epochs = set(range(STAGE_C_EPOCHS))
    if len(rows) != STAGE_C_EPOCHS or set(by_epoch) != expected_epochs:
        raise ValueError(f"Stage C curve epoch set drift: {sorted(by_epoch)}")
    for epoch, row in by_epoch.items():
        for key in ("epe_m", "rmse_m", "scale_ratio", "coverage", "pred_gt_8m_fraction"):
            value = float(row[key])
            if not math.isfinite(value):
                raise ValueError(f"Stage C epoch {epoch} has non-finite {key}")
        if int(row["image_count"]) != SOURCE_COUNTS["val"]:
            raise ValueError(f"Stage C epoch {epoch} validation count drift")
    final = by_epoch[STAGE_C_EPOCHS - 1]
    epe_improvement = 1.0 - float(final["epe_m"]) / BASELINE["epe_m"]
    rmse_improvement = 1.0 - float(final["rmse_m"]) / BASELINE["rmse_m"]
    checks = {
        "raw_epe_improvement_ge_10pct": epe_improvement >= FIVE_EPOCH_EPE_IMPROVEMENT_MIN,
        "raw_rmse_improvement_ge_30pct": rmse_improvement >= FIVE_EPOCH_RMSE_IMPROVEMENT_MIN,
        "finite_positive_coverage_100pct": float(final["coverage"]) == 1.0,
        "invalid_nonfinite_count_zero": int(final["invalid_nonfinite_count"]) == 0,
        "invalid_nonpositive_count_zero": int(final["invalid_nonpositive_count"]) == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "baseline": BASELINE,
        "thresholds": {
            "epe_improvement_min": FIVE_EPOCH_EPE_IMPROVEMENT_MIN,
            "rmse_improvement_min": FIVE_EPOCH_RMSE_IMPROVEMENT_MIN,
            "derived_epe_max_m": BASELINE["epe_m"] * (1.0 - FIVE_EPOCH_EPE_IMPROVEMENT_MIN),
            "derived_rmse_max_m": BASELINE["rmse_m"] * (1.0 - FIVE_EPOCH_RMSE_IMPROVEMENT_MIN),
        },
        "improvements": {"epe": epe_improvement, "rmse": rmse_improvement},
        "final": dict(final),
    }


def run_stage_c(
    config: RunConfig,
    *,
    yolo_factory: Callable[[str], Any] | None = None,
    diagnostics_runner: Callable[..., dict[str, Any]] = run_diagnostics,
    environment_reader: Callable[[], dict[str, Any]] = _environment,
) -> dict[str, Any]:
    model_path = config.model.resolve()
    data_path = config.data.resolve()
    destination = config.output_dir.resolve()
    if config.lane not in STAGE_C_LANES:
        raise ValueError(f"unsupported Stage C lane: {config.lane}")
    source_identity = source_code_identity(config.source_commit)
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"missing official Stage C checkpoint: {model_path}")
    if sha256_file(model_path) != OFFICIAL_PT_SHA256:
        raise ValueError("Stage C official checkpoint SHA drift")
    if not data_path.is_file():
        raise FileNotFoundError(f"missing Stage C dataset YAML: {data_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    manifest_path = destination / "run_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": _utc_now(),
        "lane": config.lane,
        "phase": "five-epoch-early-gate",
        "source_code": source_identity,
        "source_checkpoint": {"path": str(model_path), "sha256": OFFICIAL_PT_SHA256},
        "environment": environment_reader(),
    }
    _write_json(manifest_path, manifest)
    try:
        source_audit = audit_frozen_front_source(data_path)
        overrides = training_overrides(config, source_audit)
        manifest["source_audit"] = source_audit
        manifest["effective_overrides"] = overrides
        manifest["training_contract"] = {
            "lane": config.lane,
            "native_hw": list(NATIVE_HW),
            "train_rows": SOURCE_COUNTS["train"],
            "val_rows": SOURCE_COUNTS["val"],
            "test_split_opened": False,
            "epochs": STAGE_C_EPOCHS,
            "batch": STAGE_C_BATCH,
            "nbs": STAGE_C_NBS,
            "accumulate": 1,
            "updates_per_epoch": math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH),
            "optimizer_updates": STAGE_C_EPOCHS * math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH),
            "automatic_calibration": False,
            "oom_auto_batch": False,
            "nan_recovery": False,
        }
        _write_json(manifest_path, manifest)
        if yolo_factory is None:
            from ultralytics import YOLO

            yolo_factory = YOLO
        model = yolo_factory(str(model_path))
        if getattr(model, "task", None) != "depth":
            raise ValueError(f"Stage C checkpoint task must be depth, got {getattr(model, 'task', None)!r}")
        calibration_reset = _reset_depth_calibration_for_training(model)
        snapshot_dir = destination / "snapshots"
        snapshot_dir.mkdir()
        step0 = _save_identity_step0(model, snapshot_dir / "step0000.pt")
        from ultralytics.nn.modules.head import Depth

        heads = [module for module in model.model.modules() if isinstance(module, Depth)]
        if len(heads) != 1:
            raise RuntimeError(f"expected exactly one official Depth head, found {len(heads)}")
        equivalence = verify_forward_and_gradient_contract(heads[0])
        manifest.update(
            {
                "calibration_reset": calibration_reset,
                "step0": step0,
                "forward_gradient_contract": equivalence,
            }
        )
        _write_json(manifest_path, manifest)

        with depth_forward_lane(config.lane) as lane_contract:
            manifest["lane_contract"] = lane_contract
            _write_json(manifest_path, manifest)
            model.train(trainer=StageCTrainer, **overrides)
        trainer = getattr(model, "trainer", None)
        if not isinstance(trainer, StageCTrainer):
            raise RuntimeError(f"YOLO did not retain StageCTrainer: {type(trainer).__name__}")
        train_dir = destination / "train"
        if Path(trainer.save_dir).resolve() != train_dir:
            raise RuntimeError(f"Ultralytics wrote unexpected Stage C train directory: {trainer.save_dir}")
        trainer._assert_exact_completion()
        updates_per_epoch = math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH)
        checkpoints = [
            _verify_epoch_checkpoint(train_dir / "weights" / f"epoch{epoch}.pt", epoch, updates_per_epoch)
            for epoch in range(STAGE_C_EPOCHS)
        ]
        manifest["training_completed_at"] = _utc_now()
        manifest["trainer"] = {
            "epoch_zero_based": trainer.epoch,
            "pipeline_build_count": trainer._pipeline_build_count,
            "optimizer_updates": trainer.optimizer_update_count,
            "ema_updates": int(trainer.ema.updates),
            "epoch_records": trainer.epoch_records,
            "loader_audit": trainer.loader_audit,
        }
        manifest["checkpoints"] = checkpoints
        _write_json(manifest_path, manifest)

        diagnostics_root = destination / "diagnostics"
        diagnostics_root.mkdir()
        rows = []
        for epoch in range(STAGE_C_EPOCHS):
            checkpoint = train_dir / "weights" / f"epoch{epoch}.pt"
            report = diagnostics_runner(
                checkpoint,
                data_path,
                diagnostics_root / f"epoch{epoch}",
                split="val",
                surface_name="native",
                calibration_mode="identity",
                device=str(config.device),
                batch=STAGE_C_BATCH,
                subset_count=None,
                quantile_capacity=DEFAULT_QUANTILE_CAPACITY,
                expected_data_yaml_sha256=SOURCE_DATA_YAML_SHA256,
                expected_source_count=SOURCE_COUNTS["val"],
            )
            rows.append(_curve_row(epoch, (epoch + 1) * updates_per_epoch, checkpoint, report))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        curve_json = destination / "raw_metric_curve.json"
        _write_json(
            curve_json,
            {"schema_version": 1, "protocol": "Stage A raw/native/identity", "lane": config.lane, "rows": rows},
        )
        curve_csv = destination / "raw_metric_curve.csv"
        csv_rows = [{**row, "per_scene": json.dumps(row["per_scene"], sort_keys=True)} for row in rows]
        with curve_csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        gate = evaluate_five_epoch_gate(rows)
        gate_path = destination / "gate5.json"
        _write_json(gate_path, gate)
        manifest.update(
            {
                "status": "completed",
                "completed_at": _utc_now(),
                "gate5": gate,
                "artifacts": {
                    "raw_metric_curve_json": str(curve_json),
                    "raw_metric_curve_json_sha256": sha256_file(curve_json),
                    "raw_metric_curve_csv": str(curve_csv),
                    "raw_metric_curve_csv_sha256": sha256_file(curve_csv),
                    "gate5_json": str(gate_path),
                    "gate5_json_sha256": sha256_file(gate_path),
                },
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
        description="Run one frozen five-epoch native YOLO26-Depth Stage-C control or clamp-gradient lane."
    )
    parser.add_argument("--model", type=Path, required=True, help="Official yolo26n-depth.pt.")
    parser.add_argument("--data", type=Path, required=True, help="Frozen front-only DiscoverMonoDepth YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh task-owned run directory.")
    parser.add_argument("--device", required=True, help="One explicit Ultralytics device such as 0.")
    parser.add_argument("--lane", choices=STAGE_C_LANES, required=True)
    parser.add_argument("--source-commit", required=True, help="Full immutable local Git commit for this source copy.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = run_stage_c(
        RunConfig(
            model=args.model,
            data=args.data,
            output_dir=args.output_dir,
            device=args.device,
            lane=args.lane,
            source_commit=args.source_commit,
        )
    )
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    if not result.get("gate5", {}).get("passed", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
