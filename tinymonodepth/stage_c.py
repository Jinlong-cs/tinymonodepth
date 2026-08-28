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
import subprocess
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
STAGE_C_EPOCH_CHOICES = (5, 20)
STAGE_C_BATCH = 8
STAGE_C_NBS = 8
STAGE_C_SEED = 42
STAGE_C_LANES = ("control", "clamp-ste")

SOURCE_DATA_YAML_SHA256 = "e57efef42c12b68bce6f30c8cdf20198607575f9bbd7c9f574993fcdf0bad6a8"
SOURCE_TRAIN_LIST_SHA256 = "ab6d766b9e5a5a9a28baeb611efecab5da8e4d34fe50887021f33bce83a6e7ab"
SOURCE_VAL_LIST_SHA256 = "0822238ce5528e201336aa8e2064c3e89451f645723a84de6b7b63c013775549"
SOURCE_DATASET_IDENTITY_SHA256 = "4a235a90689dabc6a32df8335c3cc2ec6ba3d65bfd83d6322794840ca12980cc"
SOURCE_TRAIN_MEMBERSHIP_SHA256 = "26911f570b828ca976b8071d0088bb22193d30f9445f6041bf4006940ee48a16"
SOURCE_VAL_MEMBERSHIP_SHA256 = "fa62763470ef6051bc9b37df5ef4a3bb87471fcdd78d16fb1e6f59ee352ef549"
OFFICIAL_PT_SHA256 = "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9"
UPSTREAM_DEPTH_FORWARD_SHA256 = "300a98f15f4a75c167be9f3489f3a09b412ee674346fb1986306dfdc8140f659"

SOURCE_IDENTITY_PATHS = (
    "run_stage_c.py",
    "tinymonodepth/__init__.py",
    "tinymonodepth/checkpoint.py",
    "tinymonodepth/contracts.py",
    "tinymonodepth/diagnostics.py",
    "tinymonodepth/evaluation.py",
    "tinymonodepth/hashing.py",
    "tinymonodepth/micro_overfit.py",
    "tinymonodepth/preprocess.py",
    "tinymonodepth/stage_c.py",
    "tinymonodepth/training.py",
    "tests/test_stage_c.py",
)

SOURCE_COUNTS = {"train": 2903, "val": 768}
SOURCE_VALID_PIXEL_COUNT = 163_912_907
SOURCE_TRUE_HEAD_TOTAL_COUNT = 10_813_440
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
TWENTY_EPOCH_EPE_MAX_M = 2.75
TWENTY_EPOCH_RMSE_MAX_M = 7.71
TWENTY_EPOCH_SATURATION_REDUCTION_MIN = 0.90
TWENTY_EPOCH_SCENE_RMSE_REGRESSION_MAX = 0.10


@dataclass(frozen=True)
class RunConfig:
    model: Path
    data: Path
    output_dir: Path
    device: str
    lane: str
    source_commit: str
    epochs: int = STAGE_C_EPOCHS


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


def _json_payload_sha256(payload: Any) -> str:
    serialized = json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(serialized.encode()).hexdigest()


def source_code_identity(source_commit: str) -> dict[str, Any]:
    """Bind every Stage-C runtime dependency to the checked-out immutable Git commit."""
    if re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise ValueError("Stage C --source-commit must be a full lowercase 40-hex Git commit")
    root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Stage C source root is not a readable Git checkout: {root}") from exc
    if head != source_commit:
        raise ValueError(f"Stage C source HEAD mismatch: got {head}, expected {source_commit}")
    files = {}
    for relative in SOURCE_IDENTITY_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Stage C source identity file is missing: {path}")
        live_sha = sha256_file(path)
        try:
            committed = subprocess.run(
                ["git", "-C", str(root), "show", f"{source_commit}:{relative}"],
                check=True,
                capture_output=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Stage C source file is not present in commit {source_commit}: {relative}") from exc
        committed_sha = hashlib.sha256(committed).hexdigest()
        if live_sha != committed_sha:
            raise ValueError(
                f"Stage C source file differs from commit {source_commit}: {relative} "
                f"live={live_sha} committed={committed_sha}"
            )
        files[relative] = live_sha
    return {
        "commit": source_commit,
        "git_head": head,
        "commit_verified": True,
        "root": str(root),
        "files": files,
    }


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
    """Frozen native trainer with exact update and recovery fail-closed checks."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None) -> None:
        custom = dict(overrides or {})
        try:
            self.stage_c_cache_dir = Path(custom.pop("_stage_c_cache_dir")).resolve()
            self.expected_membership = dict(custom.pop("_stage_c_membership"))
            self.stage_c_lane = str(custom.pop("_stage_c_lane"))
            self.stage_c_epochs = int(custom.pop("_stage_c_epochs"))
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
        if self.stage_c_epochs not in STAGE_C_EPOCH_CHOICES:
            raise ValueError(f"invalid Stage C epoch count: {self.stage_c_epochs}")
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
        if self.epochs != self.stage_c_epochs or self.args.time is not None:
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
        expected_updates = self.stage_c_epochs * updates_per_epoch
        if self.optimizer_update_count != expected_updates or int(self.ema.updates) != expected_updates:
            raise RuntimeError(
                f"Stage C ended at optimizer/EMA {self.optimizer_update_count}/{int(self.ema.updates)}, "
                f"expected {expected_updates}/{expected_updates}"
            )
        if self.epoch != self.stage_c_epochs - 1:
            raise RuntimeError(f"Stage C ended at epoch {self.epoch}, expected {self.stage_c_epochs - 1}")
        expected_names = [f"epoch{epoch}.pt" for epoch in range(self.stage_c_epochs)]
        actual_names = sorted(
            (path.name for path in self.wdir.glob("epoch*.pt")),
            key=lambda name: int(name.removeprefix("epoch").removesuffix(".pt")),
        )
        if actual_names != expected_names or len(self.epoch_records) != self.stage_c_epochs:
            raise RuntimeError(f"Stage C epoch checkpoint set drift: {actual_names}")
        _assert_identity_calibration(self.ema.ema, "Stage C final EMA")

    def final_eval(self) -> None:
        self._assert_exact_completion()
        DetectionTrainer.final_eval(self)
        self._assert_exact_completion()


def _frozen_training_override_values(epochs: int) -> dict[str, Any]:
    """Return the path- and lane-independent Stage-C optimization contract."""
    return {
        "epochs": epochs,
        "batch": STAGE_C_BATCH,
        "nbs": STAGE_C_NBS,
        "imgsz": NATIVE_HW[1],
        "workers": 0,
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
        "exist_ok": True,
        "resume": False,
    }


def training_overrides(config: RunConfig, source_audit: Mapping[str, Any]) -> dict[str, Any]:
    device = str(config.device).strip()
    if not device or "," in device:
        raise ValueError("Stage C requires one explicit device and forbids DDP syntax")
    if config.lane not in STAGE_C_LANES:
        raise ValueError(f"unsupported Stage C lane: {config.lane}")
    if config.epochs not in STAGE_C_EPOCH_CHOICES:
        raise ValueError(f"Stage C epochs must be one of {STAGE_C_EPOCH_CHOICES}, got {config.epochs}")
    output = config.output_dir.resolve()
    memberships = {
        split: source_audit["splits"][split]["membership_sha256"] for split in ("train", "val")
    }
    return {
        "data": str(config.data.resolve()),
        "device": device,
        **_frozen_training_override_values(config.epochs),
        "project": str(output),
        "name": "train",
        "_stage_c_cache_dir": str(output / "cache"),
        "_stage_c_membership": memberships,
        "_stage_c_lane": config.lane,
        "_stage_c_epochs": config.epochs,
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


def _validated_gate_rows(
    rows: Sequence[Mapping[str, Any]], expected_epoch_count: int
) -> dict[int, Mapping[str, Any]]:
    by_epoch = {int(row["epoch"]): row for row in rows}
    expected_epochs = set(range(expected_epoch_count))
    if len(rows) != expected_epoch_count or set(by_epoch) != expected_epochs:
        raise ValueError(f"Stage C curve epoch set drift: {sorted(by_epoch)}")
    for epoch, row in by_epoch.items():
        for key in ("epe_m", "rmse_m", "scale_ratio", "coverage", "pred_gt_8m_fraction"):
            value = float(row[key])
            if not math.isfinite(value):
                raise ValueError(f"Stage C epoch {epoch} has non-finite {key}")
        if int(row["image_count"]) != SOURCE_COUNTS["val"]:
            raise ValueError(f"Stage C epoch {epoch} validation count drift")
        if int(row["pixel_count"]) != SOURCE_VALID_PIXEL_COUNT:
            raise ValueError(f"Stage C epoch {epoch} valid-pixel count drift")
        if int(row["true_head_total_count"]) != SOURCE_TRUE_HEAD_TOTAL_COUNT:
            raise ValueError(f"Stage C epoch {epoch} true-head denominator drift")
    return by_epoch


def evaluate_five_epoch_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_epoch = _validated_gate_rows(rows, STAGE_C_EPOCHS)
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


def evaluate_twenty_epoch_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate one 20-epoch lane before the required matched-lane comparison."""
    expected_epoch_count = 20
    by_epoch = _validated_gate_rows(rows, expected_epoch_count)
    final = by_epoch[expected_epoch_count - 1]
    expected_scenes = SOURCE_SCENE_COUNTS["val"]
    actual_scenes = final.get("per_scene", {})
    scene_counts = {
        scene: int(report.get("image_count", -1))
        for scene, report in actual_scenes.items()
        if isinstance(report, Mapping)
    }
    checks = {
        "raw_epe_le_2p75m": float(final["epe_m"]) <= TWENTY_EPOCH_EPE_MAX_M,
        "raw_rmse_le_7p71m": float(final["rmse_m"]) <= TWENTY_EPOCH_RMSE_MAX_M,
        "finite_positive_coverage_100pct": float(final["coverage"]) == 1.0,
        "invalid_nonfinite_count_zero": int(final["invalid_nonfinite_count"]) == 0,
        "invalid_nonpositive_count_zero": int(final["invalid_nonpositive_count"]) == 0,
        "validation_scenes_complete": scene_counts == expected_scenes,
    }
    eligibility_passed = all(checks.values())
    return {
        "passed": None if eligibility_passed else False,
        "status": "pending_matched_comparison" if eligibility_passed else "ineligible",
        "eligibility_passed": eligibility_passed,
        "scope": "single-lane 20-epoch eligibility; promotion still requires matched control comparison",
        "checks": checks,
        "thresholds": {
            "epe_max_m": TWENTY_EPOCH_EPE_MAX_M,
            "rmse_max_m": TWENTY_EPOCH_RMSE_MAX_M,
        },
        "comparative_checks_pending": [
            "true-head saturation reduction >=90% versus matched control",
            "both front validation scenes improve under the frozen comparison baseline",
            "no front validation scene regresses >10%",
        ],
        "final": dict(final),
    }


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_source_identity(
    manifest: Mapping[str, Any], expected_lane: str, trusted_source_identity: Mapping[str, Any]
) -> None:
    source = manifest.get("source_code", {})
    commit = source.get("commit")
    if (
        not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or source.get("git_head") != commit
        or source.get("commit_verified") is not True
    ):
        raise ValueError(f"Stage C {expected_lane} source commit proof drift")
    files = source.get("files")
    if not isinstance(files, Mapping) or set(files) != set(SOURCE_IDENTITY_PATHS):
        raise ValueError(f"Stage C {expected_lane} source file identity set drift")
    if any(not _is_sha256(files[path]) for path in SOURCE_IDENTITY_PATHS):
        raise ValueError(f"Stage C {expected_lane} source file SHA drift")
    if dict(source) != dict(trusted_source_identity):
        raise ValueError(f"Stage C {expected_lane} source identity is not trusted by the current checkout")


def _validate_environment(manifest: Mapping[str, Any], expected_lane: str) -> None:
    environment = manifest.get("environment", {})
    expected_keys = {
        "python",
        "executable",
        "platform",
        "torch",
        "torch_cuda",
        "cuda_available",
        "cuda_devices",
        "ultralytics",
    }
    if not isinstance(environment, Mapping) or set(environment) != expected_keys:
        raise ValueError(f"Stage C {expected_lane} environment field set drift")
    if (
        not str(environment["python"]).startswith("3.12.3 ")
        or not str(environment["executable"]).endswith("/.venv/bin/python")
        or not str(environment["platform"]).startswith("Linux-")
        or environment["torch"] != "2.13.0+cu130"
        or environment["torch_cuda"] != "13.0"
        or environment["cuda_available"] is not True
        or environment["cuda_devices"] != ["NVIDIA GeForce RTX 5090 D v2"]
        or environment["ultralytics"] != "8.4.130"
    ):
        raise ValueError(f"Stage C {expected_lane} frozen environment drift")


def _validate_source_audit(manifest: Mapping[str, Any], expected_lane: str) -> None:
    source_audit = manifest.get("source_audit", {})
    if (
        source_audit.get("schema_version") != 1
        or source_audit.get("data_yaml_sha256") != SOURCE_DATA_YAML_SHA256
        or source_audit.get("dataset_identity_sha256") != SOURCE_DATASET_IDENTITY_SHA256
        or source_audit.get("test_split_opened") is not False
        or int(source_audit.get("train_val_overlap", -1)) != 0
        or not isinstance(source_audit.get("data_yaml"), str)
    ):
        raise ValueError(f"Stage C {expected_lane} source audit drift")
    splits = source_audit.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {"train", "val"}:
        raise ValueError(f"Stage C {expected_lane} split identity set drift")
    expected_list_sha = {"train": SOURCE_TRAIN_LIST_SHA256, "val": SOURCE_VAL_LIST_SHA256}
    expected_membership_sha = {
        "train": SOURCE_TRAIN_MEMBERSHIP_SHA256,
        "val": SOURCE_VAL_MEMBERSHIP_SHA256,
    }
    for split in ("train", "val"):
        report = splits[split]
        if (
            not isinstance(report, Mapping)
            or int(report.get("count", -1)) != SOURCE_COUNTS[split]
            or report.get("list_sha256") != expected_list_sha[split]
            or report.get("membership_sha256") != expected_membership_sha[split]
            or report.get("scene_counts") != SOURCE_SCENE_COUNTS[split]
            or not isinstance(report.get("list"), str)
        ):
            raise ValueError(f"Stage C {expected_lane} {split} split identity drift")


def _validate_effective_overrides(manifest: Mapping[str, Any], expected_lane: str) -> None:
    overrides = manifest.get("effective_overrides", {})
    static = _frozen_training_override_values(20)
    dynamic_keys = {
        "data",
        "device",
        "project",
        "name",
        "_stage_c_cache_dir",
        "_stage_c_membership",
        "_stage_c_lane",
        "_stage_c_epochs",
    }
    if not isinstance(overrides, Mapping) or set(overrides) != set(static) | dynamic_keys:
        raise ValueError(f"Stage C {expected_lane} effective override field set drift")
    if {key: overrides.get(key) for key in static} != static:
        raise ValueError(f"Stage C {expected_lane} frozen optimization override drift")
    source_audit = manifest["source_audit"]
    project = overrides.get("project")
    cache_dir = overrides.get("_stage_c_cache_dir")
    if (
        overrides.get("data") != source_audit.get("data_yaml")
        or overrides.get("device") != "0"
        or overrides.get("name") != "train"
        or not isinstance(project, str)
        or not project
        or not isinstance(cache_dir, str)
        or str(Path(cache_dir).parent) != str(Path(project))
        or Path(cache_dir).name != "cache"
        or overrides.get("_stage_c_membership")
        != {"train": SOURCE_TRAIN_MEMBERSHIP_SHA256, "val": SOURCE_VAL_MEMBERSHIP_SHA256}
        or overrides.get("_stage_c_lane") != expected_lane
        or overrides.get("_stage_c_epochs") != 20
    ):
        raise ValueError(f"Stage C {expected_lane} dynamic override drift")


def _validate_forward_contracts(manifest: Mapping[str, Any], expected_lane: str) -> None:
    expected_lane_contract = {
        "lane": expected_lane,
        "patched": expected_lane == "clamp-ste",
        "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
        "forward_semantics": "hard clamp [-4,5] then exp",
        "backward_semantics": (
            "identity through clamp" if expected_lane == "clamp-ste" else "official hard-clamp gradient"
        ),
    }
    if manifest.get("lane_contract") != expected_lane_contract:
        raise ValueError(f"Stage C {expected_lane} lane execution contract drift")
    forward = manifest.get("forward_gradient_contract", {})
    expected_probe = {
        "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
        "gradient_probe_inputs": [-5.0, 0.0, 6.0],
        "official_gradient": [0.0, 1.0, 0.0],
        "straight_through_gradient": [1.0, 1.0, 1.0],
    }
    if {key: forward.get(key) for key in expected_probe} != expected_probe:
        raise ValueError(f"Stage C {expected_lane} gradient proof drift")
    comparisons = forward.get("comparisons")
    if not isinstance(comparisons, Mapping) or set(comparisons) != {"train", "eval"}:
        raise ValueError(f"Stage C {expected_lane} forward comparison set drift")
    expected_comparison = {"torch_equal": True, "max_abs_diff": 0.0, "shape": [1, 1, 88, 160]}
    if any(comparisons[mode] != expected_comparison for mode in ("train", "eval")):
        raise ValueError(f"Stage C {expected_lane} forward equality proof drift")


def _matched_manifest_fingerprint(manifest: Mapping[str, Any]) -> dict[str, Any]:
    source_code = manifest.get("source_code", {})
    source_audit = manifest.get("source_audit", {})
    training_contract = dict(manifest.get("training_contract", {}))
    training_contract.pop("lane", None)
    overrides = dict(manifest.get("effective_overrides", {}))
    for key in ("project", "name", "_stage_c_cache_dir", "_stage_c_lane"):
        overrides.pop(key, None)
    splits = source_audit.get("splits", {})
    split_identity = {
        split: {
            "count": splits.get(split, {}).get("count"),
            "list_sha256": splits.get(split, {}).get("list_sha256"),
            "membership_sha256": splits.get(split, {}).get("membership_sha256"),
            "scene_counts": splits.get(split, {}).get("scene_counts"),
        }
        for split in ("train", "val")
    }
    environment = manifest.get("environment", {})
    step0 = manifest.get("step0", {})
    return {
        "source_code": {
            "commit": source_code.get("commit"),
            "git_head": source_code.get("git_head"),
            "commit_verified": source_code.get("commit_verified"),
            "files": source_code.get("files"),
        },
        "source_checkpoint_sha256": manifest.get("source_checkpoint", {}).get("sha256"),
        "environment": dict(environment),
        "dataset": {
            "data_yaml": source_audit.get("data_yaml"),
            "data_yaml_sha256": source_audit.get("data_yaml_sha256"),
            "dataset_identity_sha256": source_audit.get("dataset_identity_sha256"),
            "test_split_opened": source_audit.get("test_split_opened"),
            "train_val_overlap": source_audit.get("train_val_overlap"),
            "splits": split_identity,
        },
        "training_contract": training_contract,
        "effective_overrides": overrides,
        "calibration_reset": manifest.get("calibration_reset"),
        "step0_semantics": {
            key: step0.get(key)
            for key in (
                "epoch",
                "updates",
                "task",
                "cal_a",
                "cal_b",
                "optimizer_present",
                "ema_present",
                "train_args",
            )
        },
        "forward_gradient_contract": manifest.get("forward_gradient_contract"),
    }


def _validate_twenty_epoch_manifest(
    manifest: Mapping[str, Any],
    curve: Mapping[str, Any],
    expected_lane: str,
    trusted_source_identity: Mapping[str, Any],
) -> None:
    _validate_source_identity(manifest, expected_lane, trusted_source_identity)
    _validate_environment(manifest, expected_lane)
    _validate_source_audit(manifest, expected_lane)
    _validate_effective_overrides(manifest, expected_lane)
    _validate_forward_contracts(manifest, expected_lane)

    training = manifest.get("training_contract", {})
    expected_updates_per_epoch = math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH)
    expected_updates = 20 * expected_updates_per_epoch
    expected_training = {
        "lane": expected_lane,
        "native_hw": list(NATIVE_HW),
        "train_rows": SOURCE_COUNTS["train"],
        "val_rows": SOURCE_COUNTS["val"],
        "test_split_opened": False,
        "epochs": 20,
        "batch": STAGE_C_BATCH,
        "nbs": STAGE_C_NBS,
        "accumulate": 1,
        "updates_per_epoch": expected_updates_per_epoch,
        "optimizer_updates": expected_updates,
        "automatic_calibration": False,
        "oom_auto_batch": False,
        "nan_recovery": False,
    }
    if training != expected_training:
        raise ValueError(f"Stage C {expected_lane} 20-epoch training contract drift")
    source_checkpoint = manifest.get("source_checkpoint", {})
    if (
        source_checkpoint.get("sha256") != OFFICIAL_PT_SHA256
        or not isinstance(source_checkpoint.get("path"), str)
        or Path(source_checkpoint["path"]).name != "yolo26n-depth.pt"
    ):
        raise ValueError(f"Stage C {expected_lane} source checkpoint drift")

    calibration_reset = manifest.get("calibration_reset", {})
    expected_calibration_reset = {
        "reason": "training loss supervises uncalibrated depth; epoch checkpoints must not retain source eval scale",
        "source": {"cal_a": 1.0, "cal_b": -0.19384765625},
        "training": {"cal_a": 1.0, "cal_b": 0.0},
    }
    if calibration_reset != expected_calibration_reset:
        raise ValueError(f"Stage C {expected_lane} calibration reset proof drift")

    step0 = manifest.get("step0", {})
    expected_step0 = {
        "epoch": -1,
        "updates": 0,
        "task": "depth",
        "cal_a": 1.0,
        "cal_b": 0.0,
        "optimizer_present": False,
        "ema_present": False,
    }
    if (
        {key: step0.get(key) for key in expected_step0} != expected_step0
        or not _is_sha256(step0.get("sha256"))
        or not isinstance(step0.get("path"), str)
        or int(step0.get("size_bytes", 0)) <= 0
        or step0.get("ultralytics_version") != "8.4.56"
    ):
        raise ValueError(f"Stage C {expected_lane} step0 semantics drift")
    step0_args = step0.get("train_args", {})
    if (
        step0_args.get("model") != source_checkpoint.get("path")
        or step0_args.get("task") != "depth"
        or step0_args.get("imgsz") != 768
        or step0_args.get("single_cls") is not False
        or not isinstance(step0_args.get("data"), str)
    ):
        raise ValueError(f"Stage C {expected_lane} step0 source metadata drift")

    trainer = manifest.get("trainer", {})
    if (
        int(trainer.get("epoch_zero_based", -1)) != 19
        or int(trainer.get("pipeline_build_count", -1)) != 1
        or int(trainer.get("optimizer_updates", -1)) != expected_updates
        or int(trainer.get("ema_updates", -1)) != expected_updates
    ):
        raise ValueError(f"Stage C {expected_lane} trainer completion drift")

    loader_audit = trainer.get("loader_audit")
    if not isinstance(loader_audit, Mapping) or set(loader_audit) != {"train", "val"}:
        raise ValueError(f"Stage C {expected_lane} loader audit set drift")
    expected_memberships = {
        "train": SOURCE_TRAIN_MEMBERSHIP_SHA256,
        "val": SOURCE_VAL_MEMBERSHIP_SHA256,
    }
    for split in ("train", "val"):
        report = loader_audit[split]
        expected_batches = math.ceil(SOURCE_COUNTS[split] / STAGE_C_BATCH)
        if (
            not isinstance(report, Mapping)
            or int(report.get("count", -1)) != SOURCE_COUNTS[split]
            or int(report.get("batch", -1)) != STAGE_C_BATCH
            or int(report.get("batches", -1)) != expected_batches
            or report.get("drop_last") is not False
            or report.get("augment") is not False
            or report.get("rect") is not False
            or report.get("membership_sha256") != expected_memberships[split]
            or not isinstance(report.get("label_cache"), str)
            or not _is_sha256(report.get("label_cache_sha256"))
        ):
            raise ValueError(f"Stage C {expected_lane} {split} loader audit drift")

    checkpoints = manifest.get("checkpoints", [])
    epoch_records = trainer.get("epoch_records", [])
    rows = curve.get("rows", [])
    if (
        not isinstance(checkpoints, list)
        or len(checkpoints) != 20
        or not all(isinstance(item, Mapping) for item in checkpoints)
        or not isinstance(epoch_records, list)
        or len(epoch_records) != 20
        or not all(isinstance(item, Mapping) for item in epoch_records)
        or not isinstance(rows, list)
        or len(rows) != 20
        or not all(isinstance(item, Mapping) for item in rows)
    ):
        raise ValueError(f"Stage C {expected_lane} checkpoint set drift")
    frozen_checkpoint_args = _frozen_training_override_values(20)
    overrides = manifest["effective_overrides"]
    for epoch in range(20):
        expected_epoch_updates = (epoch + 1) * expected_updates_per_epoch
        checkpoint = checkpoints[epoch]
        record = epoch_records[epoch]
        row = rows[epoch]
        checkpoint_path = checkpoint.get("path")
        checkpoint_sha = checkpoint.get("sha256")
        if (
            int(checkpoint.get("expected_epoch_zero_based", -1)) != epoch
            or int(checkpoint.get("epoch", -1)) != epoch
            or int(checkpoint.get("updates", -1)) != expected_epoch_updates
            or checkpoint.get("task") != "depth"
            or checkpoint.get("cal_a") != 1.0
            or checkpoint.get("cal_b") != 0.0
            or checkpoint.get("ultralytics_version") != "8.4.130"
            or int(checkpoint.get("size_bytes", 0)) <= 0
            or not isinstance(checkpoint_path, str)
            or not _is_sha256(checkpoint_sha)
        ):
            raise ValueError(f"Stage C {expected_lane} checkpoint {epoch} identity drift")
        checkpoint_args = checkpoint.get("train_args", {})
        if (
            {key: checkpoint_args.get(key) for key in frozen_checkpoint_args} != frozen_checkpoint_args
            or checkpoint_args.get("data") != overrides.get("data")
            or checkpoint_args.get("device") != overrides.get("device")
            or checkpoint_args.get("project") != overrides.get("project")
            or checkpoint_args.get("name") != "train"
        ):
            raise ValueError(f"Stage C {expected_lane} checkpoint {epoch} train args drift")
        if (
            int(record.get("epoch_zero_based", -1)) != epoch
            or int(record.get("optimizer_updates", -1)) != expected_epoch_updates
            or int(record.get("ema_updates", -1)) != expected_epoch_updates
            or record.get("path") != checkpoint_path
            or record.get("sha256") != checkpoint_sha
        ):
            raise ValueError(f"Stage C {expected_lane} trainer epoch record {epoch} drift")
        if (
            int(row.get("epoch", -1)) != epoch
            or int(row.get("optimizer_updates", -1)) != expected_epoch_updates
            or row.get("checkpoint") != checkpoint_path
            or row.get("checkpoint_sha256") != checkpoint_sha
        ):
            raise ValueError(f"Stage C {expected_lane} curve/checkpoint binding drift at epoch {epoch}")
        scenes = row.get("per_scene")
        if not isinstance(scenes, Mapping) or set(scenes) != set(SOURCE_SCENE_COUNTS["val"]):
            raise ValueError(f"Stage C {expected_lane} curve scene set drift at epoch {epoch}")
        for scene, expected_count in SOURCE_SCENE_COUNTS["val"].items():
            scene_report = scenes[scene]
            if not isinstance(scene_report, Mapping):
                raise ValueError(f"Stage C {expected_lane} curve scene drift: epoch={epoch} scene={scene}")
            scene_metrics = [scene_report.get(key) for key in ("epe_m", "rmse_m", "scale_ratio")]
            if (
                int(scene_report.get("image_count", -1)) != expected_count
                or int(scene_report.get("true_head_total_count", -1)) != expected_count * 88 * 160
                or not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in scene_metrics)
            ):
                raise ValueError(f"Stage C {expected_lane} curve scene drift: epoch={epoch} scene={scene}")


def compare_twenty_epoch_lanes(
    control_manifest: Mapping[str, Any],
    control_curve: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    candidate_curve: Mapping[str, Any],
    *,
    trusted_source_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the frozen matched 20-epoch clamp-gradient decision rule."""
    for label, manifest, curve, expected_lane in (
        ("control", control_manifest, control_curve, "control"),
        ("candidate", candidate_manifest, candidate_curve, "clamp-ste"),
    ):
        if manifest.get("status") != "completed" or manifest.get("lane") != expected_lane:
            raise ValueError(f"Stage C {label} manifest status/lane drift")
        if manifest.get("phase") != "twenty-epoch-extension":
            raise ValueError(f"Stage C {label} manifest phase drift")
        if curve.get("protocol") != "Stage A raw/native/identity":
            raise ValueError(f"Stage C {label} curve protocol drift")
        if curve.get("lane") != expected_lane or int(curve.get("epochs", -1)) != 20:
            raise ValueError(f"Stage C {label} curve lane/epoch drift")
        _validate_twenty_epoch_manifest(manifest, curve, expected_lane, trusted_source_identity)
        expected_curve_sha = manifest.get("artifacts", {}).get("raw_metric_curve_json_sha256")
        actual_curve_sha = _json_payload_sha256(curve)
        if expected_curve_sha != actual_curve_sha:
            raise ValueError(
                f"Stage C {label} curve hash mismatch: expected={expected_curve_sha}, actual={actual_curve_sha}"
            )
    control_fingerprint = _matched_manifest_fingerprint(control_manifest)
    candidate_fingerprint = _matched_manifest_fingerprint(candidate_manifest)
    if control_fingerprint != candidate_fingerprint:
        raise ValueError("Stage C 20-epoch manifests are not matched outside the declared lane")

    control_gate = evaluate_twenty_epoch_gate(control_curve.get("rows", []))
    candidate_gate = evaluate_twenty_epoch_gate(candidate_curve.get("rows", []))
    control_final = control_gate["final"]
    candidate_final = candidate_gate["final"]
    control_total = int(control_final["true_head_total_count"])
    candidate_total = int(candidate_final["true_head_total_count"])
    if control_total <= 0 or candidate_total != control_total:
        raise ValueError(
            f"Stage C saturation denominator mismatch: control={control_total}, candidate={candidate_total}"
        )
    control_saturated = int(control_final["true_head_ge_5_count"])
    candidate_saturated = int(candidate_final["true_head_ge_5_count"])
    if min(control_saturated, candidate_saturated) < 0 or max(control_saturated, candidate_saturated) > control_total:
        raise ValueError("Stage C saturation counts are outside [0, true_head_total_count]")
    if control_saturated == 0:
        saturation_reduction = None
        saturation_passed = candidate_saturated == 0
        saturation_comparison_mode = "both_zero" if candidate_saturated == 0 else "control_zero_candidate_nonzero"
    else:
        saturation_reduction = 1.0 - candidate_saturated / control_saturated
        saturation_passed = saturation_reduction >= TWENTY_EPOCH_SATURATION_REDUCTION_MIN
        saturation_comparison_mode = "ratio"

    control_scenes = control_final.get("per_scene", {})
    candidate_scenes = candidate_final.get("per_scene", {})
    if set(control_scenes) != set(SOURCE_SCENE_COUNTS["val"]) or set(candidate_scenes) != set(control_scenes):
        raise ValueError("Stage C matched comparison scene set drift")
    scene_comparisons = {}
    for scene, expected_count in SOURCE_SCENE_COUNTS["val"].items():
        control_scene = control_scenes[scene]
        candidate_scene = candidate_scenes[scene]
        if int(control_scene["image_count"]) != expected_count or int(candidate_scene["image_count"]) != expected_count:
            raise ValueError(f"Stage C matched comparison scene count drift: {scene}")
        control_epe = float(control_scene["epe_m"])
        candidate_epe = float(candidate_scene["epe_m"])
        control_rmse = float(control_scene["rmse_m"])
        candidate_rmse = float(candidate_scene["rmse_m"])
        if min(control_epe, candidate_epe, control_rmse, candidate_rmse) < 0 or not all(
            math.isfinite(value) for value in (control_epe, candidate_epe, control_rmse, candidate_rmse)
        ):
            raise ValueError(f"Stage C matched comparison has invalid scene metrics: {scene}")
        scene_comparisons[scene] = {
            "image_count": expected_count,
            "control_epe_m": control_epe,
            "candidate_epe_m": candidate_epe,
            "epe_strictly_improved": candidate_epe < control_epe,
            "epe_improvement": 1.0 - candidate_epe / control_epe if control_epe > 0 else None,
            "control_rmse_m": control_rmse,
            "candidate_rmse_m": candidate_rmse,
            "rmse_ratio": candidate_rmse / control_rmse if control_rmse > 0 else None,
            "rmse_regression_le_10pct": candidate_rmse <= control_rmse * (
                1.0 + TWENTY_EPOCH_SCENE_RMSE_REGRESSION_MAX
            ),
        }
    checks = {
        "control_eligibility_passed": bool(control_gate["eligibility_passed"]),
        "candidate_eligibility_passed": bool(candidate_gate["eligibility_passed"]),
        "true_head_saturation_reduction_ge_90pct": saturation_passed,
        "both_scene_epe_strictly_improve": all(
            report["epe_strictly_improved"] for report in scene_comparisons.values()
        ),
        "no_scene_rmse_regression_gt_10pct": all(
            report["rmse_regression_le_10pct"] for report in scene_comparisons.values()
        ),
    }
    passed = all(checks.values())
    control_eligible = bool(control_gate["eligibility_passed"])
    if not control_eligible:
        selected_candidate = None
        next_lane = None
        stop_reason = "matched control is ineligible; stop and investigate before another single-variable lane"
    elif passed:
        selected_candidate = "clamp-ste"
        next_lane = None
        stop_reason = None
    else:
        selected_candidate = None
        next_lane = "metric-loss"
        stop_reason = None
    return {
        "schema_version": 1,
        "protocol": "matched final-epoch19 raw/native/identity comparison",
        "control_lane": "control",
        "candidate_lane": "clamp-ste",
        "passed": passed,
        "checks": checks,
        "thresholds": {
            "candidate_epe_max_m": TWENTY_EPOCH_EPE_MAX_M,
            "candidate_rmse_max_m": TWENTY_EPOCH_RMSE_MAX_M,
            "saturation_reduction_min": TWENTY_EPOCH_SATURATION_REDUCTION_MIN,
            "scene_rmse_regression_max": TWENTY_EPOCH_SCENE_RMSE_REGRESSION_MAX,
            "scene_epe_rule": "candidate must be strictly lower than matched control in both scenes",
        },
        "saturation": {
            "denominator": control_total,
            "control_ge_5_count": control_saturated,
            "candidate_ge_5_count": candidate_saturated,
            "reduction": saturation_reduction,
            "comparison_mode": saturation_comparison_mode,
        },
        "aggregate": {
            "control_epe_m": control_final["epe_m"],
            "candidate_epe_m": candidate_final["epe_m"],
            "control_rmse_m": control_final["rmse_m"],
            "candidate_rmse_m": candidate_final["rmse_m"],
        },
        "per_scene": scene_comparisons,
        "selected_candidate": selected_candidate,
        "next_lane": next_lane,
        "stop_reason": stop_reason,
        "matched_fingerprint": control_fingerprint,
    }


def write_twenty_epoch_comparison(
    control_manifest_path: str | Path,
    control_curve_path: str | Path,
    candidate_manifest_path: str | Path,
    candidate_curve_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Write one fresh, hashed matched-lane decision artifact."""
    inputs = {
        "control_manifest": Path(control_manifest_path).resolve(strict=True),
        "control_curve": Path(control_curve_path).resolve(strict=True),
        "candidate_manifest": Path(candidate_manifest_path).resolve(strict=True),
        "candidate_curve": Path(candidate_curve_path).resolve(strict=True),
    }
    destination = Path(output_path).resolve()
    if destination.exists():
        raise FileExistsError(f"Stage C comparison output already exists: {destination}")
    payloads = {
        name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()
    }
    for prefix in ("control", "candidate"):
        expected_curve_sha = payloads[f"{prefix}_manifest"].get("artifacts", {}).get(
            "raw_metric_curve_json_sha256"
        )
        actual_curve_sha = sha256_file(inputs[f"{prefix}_curve"])
        if expected_curve_sha != actual_curve_sha:
            raise ValueError(
                f"Stage C {prefix} curve file SHA mismatch: "
                f"expected={expected_curve_sha}, actual={actual_curve_sha}"
            )
    trusted_source_identity = source_code_identity(
        str(payloads["control_manifest"].get("source_code", {}).get("commit"))
    )
    report = compare_twenty_epoch_lanes(
        payloads["control_manifest"],
        payloads["control_curve"],
        payloads["candidate_manifest"],
        payloads["candidate_curve"],
        trusted_source_identity=trusted_source_identity,
    )
    report["created_at"] = _utc_now()
    report["inputs"] = {
        name: {"path": str(path), "sha256": sha256_file(path)} for name, path in inputs.items()
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json(destination, report)
    return report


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
    if config.epochs not in STAGE_C_EPOCH_CHOICES:
        raise ValueError(f"Stage C epochs must be one of {STAGE_C_EPOCH_CHOICES}, got {config.epochs}")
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
        "phase": "five-epoch-early-gate" if config.epochs == 5 else "twenty-epoch-extension",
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
            "epochs": config.epochs,
            "batch": STAGE_C_BATCH,
            "nbs": STAGE_C_NBS,
            "accumulate": 1,
            "updates_per_epoch": math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH),
            "optimizer_updates": config.epochs * math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH),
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
            for epoch in range(config.epochs)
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
        for epoch in range(config.epochs):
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
            {
                "schema_version": 1,
                "protocol": "Stage A raw/native/identity",
                "lane": config.lane,
                "epochs": config.epochs,
                "rows": rows,
            },
        )
        curve_csv = destination / "raw_metric_curve.csv"
        csv_rows = [{**row, "per_scene": json.dumps(row["per_scene"], sort_keys=True)} for row in rows]
        with curve_csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        gate = evaluate_five_epoch_gate(rows) if config.epochs == 5 else evaluate_twenty_epoch_gate(rows)
        gate_key = "gate5" if config.epochs == 5 else "gate20_eligibility"
        gate_path = destination / ("gate5.json" if config.epochs == 5 else "gate20-eligibility.json")
        _write_json(gate_path, gate)
        manifest.update(
            {
                "status": "completed",
                "completed_at": _utc_now(),
                gate_key: gate,
                "artifacts": {
                    "raw_metric_curve_json": str(curve_json),
                    "raw_metric_curve_json_sha256": sha256_file(curve_json),
                    "raw_metric_curve_csv": str(curve_csv),
                    "raw_metric_curve_csv_sha256": sha256_file(curve_csv),
                    f"{gate_key}_json": str(gate_path),
                    f"{gate_key}_json_sha256": sha256_file(gate_path),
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
        description="Run one frozen native YOLO26-Depth Stage-C control or clamp-gradient lane."
    )
    parser.add_argument("--model", type=Path, required=True, help="Official yolo26n-depth.pt.")
    parser.add_argument("--data", type=Path, required=True, help="Frozen front-only DiscoverMonoDepth YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh task-owned run directory.")
    parser.add_argument("--device", required=True, help="One explicit Ultralytics device such as 0.")
    parser.add_argument("--lane", choices=STAGE_C_LANES, required=True)
    parser.add_argument(
        "--epochs",
        type=int,
        choices=STAGE_C_EPOCH_CHOICES,
        default=STAGE_C_EPOCHS,
        help="Run the frozen 5-epoch early gate or the matched 20-epoch extension.",
    )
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
            epochs=args.epochs,
        )
    )
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    gate_key = "gate5" if args.epochs == 5 else "gate20_eligibility"
    gate = result.get(gate_key, {})
    run_passed = gate.get("passed", False) if args.epochs == 5 else gate.get("eligibility_passed", False)
    if not run_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
