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
from functools import partial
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
from ultralytics.utils.loss import DepthLoss26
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
STAGE_C_EPOCH_CHOICES = (5, 20, 100)
STAGE_C_BATCH = 8
STAGE_C_NBS = 8
STAGE_C_SEED = 42
STAGE_C_LANES = ("control", "clamp-ste", "metric-loss", "range-penalty")
STAGE_C_STE_LANES = frozenset({"clamp-ste", "metric-loss", "range-penalty"})
STAGE_C_METRIC_LANES = frozenset({"metric-loss", "range-penalty"})
STAGE_C_HEAD_HW = (NATIVE_HW[0] // 4, NATIVE_HW[1] // 4)
STAGE_C_PRIVATE_OVERRIDE_KEYS = (
    "_stage_c_cache_dir",
    "_stage_c_membership",
    "_stage_c_lane",
    "_stage_c_epochs",
)

SOURCE_DATA_YAML_SHA256 = "e57efef42c12b68bce6f30c8cdf20198607575f9bbd7c9f574993fcdf0bad6a8"
SOURCE_TRAIN_LIST_SHA256 = "ab6d766b9e5a5a9a28baeb611efecab5da8e4d34fe50887021f33bce83a6e7ab"
SOURCE_VAL_LIST_SHA256 = "0822238ce5528e201336aa8e2064c3e89451f645723a84de6b7b63c013775549"
SOURCE_DATASET_IDENTITY_SHA256 = "4a235a90689dabc6a32df8335c3cc2ec6ba3d65bfd83d6322794840ca12980cc"
SOURCE_TRAIN_MEMBERSHIP_SHA256 = "26911f570b828ca976b8071d0088bb22193d30f9445f6041bf4006940ee48a16"
SOURCE_VAL_MEMBERSHIP_SHA256 = "fa62763470ef6051bc9b37df5ef4a3bb87471fcdd78d16fb1e6f59ee352ef549"
OFFICIAL_PT_SHA256 = "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9"
UPSTREAM_DEPTH_FORWARD_SHA256 = "300a98f15f4a75c167be9f3489f3a09b412ee674346fb1986306dfdc8140f659"
UPSTREAM_DEPTH_LOSS_SHA256 = "934817ba0a76610802919990864a8c87fbe4e6e1e453cd25bcbd6adb1bf9ac17"
METRIC_SMOOTH_L1_BETA_M = 1.0
METRIC_SMOOTH_L1_WEIGHT = 1.0
RANGE_PENALTY_MAX_DEPTH_M = 8.0
RANGE_PENALTY_LOG_THRESHOLD = math.log(RANGE_PENALTY_MAX_DEPTH_M)
RANGE_PENALTY_WEIGHT = 1.0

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
DIRECT_20_AUTHORIZATION_MODE = "revision-8-option-b-direct-20"


@dataclass(frozen=True)
class RunConfig:
    model: Path
    data: Path
    output_dir: Path
    device: str
    lane: str
    source_commit: str
    epochs: int = STAGE_C_EPOCHS
    five_epoch_decision: Path | None = None
    predecessor_decision: Path | None = None
    reference_decision: Path | None = None
    direct_20_authorized: bool = False
    diagnostic_five_epoch_decision: Path | None = None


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


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Compare JSON-like values without Python's bool/int coercion.

    Ordinary Python equality considers ``True == 1`` and ``20.0 == 20``.
    Decision artifacts are an authenticated protocol, so a type-only tamper
    must not be accepted merely because its numeric value compares equal.
    Containers are traversed recursively while preserving mapping keys and
    list order.
    """
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        if set(left) != set(right):
            return False
        return all(_strict_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_json_equal(item_left, item_right) for item_left, item_right in zip(left, right)
        )
    return left == right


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


def source_code_identity_at_commit(source_commit: str, *, root: str | None = None) -> dict[str, Any]:
    """Reopen an immutable ancestor commit for cross-revision lineage checks.

    Revision 8 deliberately permits the already-audited Revision-7 C1-20
    decision to remain the direct predecessor of a fresh C2-20 run.  The
    ancestor is verified from Git objects rather than from the live checkout;
    its recorded run-root is retained so the identity compares byte-for-byte
    with the historical manifest.
    """
    if re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise ValueError("Stage C ancestor source commit must be a full lowercase 40-hex Git commit")
    repo_root = Path(__file__).resolve().parents[1]
    try:
        subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"{source_commit}^{{commit}}"],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Stage C ancestor source commit is not present: {source_commit}") from exc
    files = {}
    for relative in SOURCE_IDENTITY_PATHS:
        try:
            committed = subprocess.run(
                ["git", "-C", str(repo_root), "show", f"{source_commit}:{relative}"],
                check=True,
                capture_output=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"Stage C ancestor source file is not present in commit {source_commit}: {relative}"
            ) from exc
        files[relative] = hashlib.sha256(committed).hexdigest()
    return {
        "commit": source_commit,
        "git_head": source_commit,
        "commit_verified": True,
        "root": str(root) if root is not None else str(repo_root),
        "files": files,
    }


def _trusted_core(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Drop internal legacy-identity bookkeeping before manifest equality."""
    return {key: value for key, value in identity.items() if not str(key).startswith("_")}


def _augment_trusted_source_identity(
    trusted_source_identity: Mapping[str, Any], manifests: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Add explicitly reopened ancestor identities without weakening the current source pin."""
    trusted = dict(trusted_source_identity)
    legacy = dict(trusted.get("_legacy_source_identities", {}))
    current_commit = _trusted_core(trusted).get("commit")
    for manifest in manifests:
        source = manifest.get("source_code", {})
        commit = source.get("commit") if isinstance(source, Mapping) else None
        if not isinstance(commit, str) or commit == current_commit:
            continue
        if not isinstance(source, Mapping):
            raise ValueError("Stage C lineage source identity is not an object")
        try:
            identity = source_code_identity_at_commit(commit, root=source.get("root"))
        except ValueError as exc:
            raise ValueError(
                f"Stage C lineage source identity is not trusted by the current checkout: {commit}"
            ) from exc
        if not _strict_json_equal(dict(source), identity):
            raise ValueError(f"Stage C lineage source identity does not match Git commit {commit}")
        legacy[commit] = identity
    if legacy:
        trusted["_legacy_source_identities"] = legacy
    return trusted


def _augment_trusted_source_identity_for_decision(
    decision: Mapping[str, Any], trusted_source_identity: Mapping[str, Any]
) -> dict[str, Any]:
    """Reopen candidate manifests in a decision so ancestor source pins are explicit."""
    inputs = decision.get("inputs", {})
    manifests = []
    if isinstance(inputs, Mapping):
        for name, record in inputs.items():
            if not str(name).endswith("manifest") or not isinstance(record, Mapping):
                continue
            path = record.get("path")
            if not isinstance(path, str):
                continue
            manifest_path = Path(path).resolve(strict=True)
            if sha256_file(manifest_path) != record.get("sha256"):
                raise ValueError(f"Stage C decision {name} SHA mismatch")
            manifests.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    return _augment_trusted_source_identity(trusted_source_identity, manifests)


def _direct_20_authorization(source_commit: str, predecessor_source_commit: str) -> dict[str, Any]:
    """Return the exact Revision-8 Option-B authorization marker.

    This marker is intentionally not a free-form bypass: it is valid only for
    the metric-loss 20-epoch lane, which must still bind a failed C1-20
    predecessor and a same-epoch control comparison.
    """
    return {
        "mode": DIRECT_20_AUTHORIZATION_MODE,
        "candidate_lane": "metric-loss",
        "predecessor_lane": "clamp-ste",
        "predecessor_epochs": 20,
        "requires_failed_predecessor": True,
        "requires_control_20": True,
        "five_epoch_prerequisite": "not-required",
        "source_commit": source_commit,
        "predecessor_source_commit": predecessor_source_commit,
    }


def _direct_20_predecessor_source_commit(decision_path: str | Path) -> str:
    """Extract the C1-20 candidate source pin for direct C2-20 launch checks.

    The dedicated C1-20 decision stores its clamp-STE run under
    ``candidate_manifest``.  The fallback to ``predecessor_manifest`` keeps
    compatibility with cumulative decision artifacts while still requiring a
    concrete, authenticated manifest record and a full commit identity.
    """
    payload = json.loads(Path(decision_path).resolve(strict=True).read_text(encoding="utf-8"))
    inputs = payload.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("--direct-20-authorized predecessor decision inputs are missing")
    record = inputs.get("candidate_manifest")
    if record is None:
        record = inputs.get("predecessor_manifest")
    manifest_path = record.get("path") if isinstance(record, Mapping) else None
    manifest_sha = record.get("sha256") if isinstance(record, Mapping) else None
    if not isinstance(manifest_path, str) or not Path(manifest_path).is_absolute() or not _is_sha256(manifest_sha):
        raise ValueError("--direct-20-authorized predecessor decision lacks predecessor manifest")
    manifest_file = Path(manifest_path).resolve(strict=True)
    if sha256_file(manifest_file) != manifest_sha:
        raise ValueError("--direct-20-authorized predecessor manifest SHA mismatch")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    source_commit = manifest.get("source_code", {}).get("commit")
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise ValueError("--direct-20-authorized predecessor source commit is missing or invalid")
    return source_commit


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
        membership_sha = _membership_sha256(membership)
        expected_membership_sha = {
            "train": SOURCE_TRAIN_MEMBERSHIP_SHA256,
            "val": SOURCE_VAL_MEMBERSHIP_SHA256,
        }[split]
        if membership_sha != expected_membership_sha:
            raise ValueError(f"front {split} resolved membership SHA drift")
        reports[split] = {
            "count": len(membership),
            "list": str(list_path),
            "list_sha256": expected_hashes[split],
            "membership_sha256": membership_sha,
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


def _upstream_depth_loss_sha256() -> str:
    return hashlib.sha256(inspect.getsource(DepthLoss26).encode()).hexdigest()


def _loss_definition(lane: str) -> dict[str, Any]:
    if lane not in STAGE_C_LANES:
        raise ValueError(f"unsupported Stage C lane: {lane}")
    metric_enabled = lane in STAGE_C_METRIC_LANES
    range_enabled = lane == "range-penalty"
    loss_names = ["dlog_loss", "dgrad_loss"]
    if metric_enabled:
        loss_names.append("dmetric_loss")
    if range_enabled:
        loss_names.append("drange_loss")
    return {
        "lane": lane,
        "criterion": "StageCCumulativeDepthLoss" if metric_enabled else "DepthLoss26",
        "upstream_depth_loss_sha256": UPSTREAM_DEPTH_LOSS_SHA256,
        "loss_names": loss_names,
        "base": {
            "dlog_weight": 1.0,
            "dgrad_weight": 0.5,
            "dlam": 0.0,
            "interpretation": "log-RMSE plus multi-scale log-gradient loss",
        },
        "metric_smooth_l1": {
            "enabled": metric_enabled,
            "space": "decoded metres",
            "beta_m": METRIC_SMOOTH_L1_BETA_M,
            "weight": METRIC_SMOOTH_L1_WEIGHT,
            "valid_mask": "gt_depth > 0.001",
            "resize": "bilinear to GT shape, align_corners=True",
            "reduction": "mean over valid pixels",
            "prediction_clipping": False,
            "extra_target_max_mask": False,
        },
        "range_penalty": {
            "enabled": range_enabled,
            "space": "raw log depth before clamp and exp",
            "formula": "mean(relu(raw_log_depth - log(8.0)))",
            "max_depth_m": RANGE_PENALTY_MAX_DEPTH_M,
            "log_threshold": RANGE_PENALTY_LOG_THRESHOLD,
            "weight": RANGE_PENALTY_WEIGHT,
            "mask": "complete raw head grid",
            "reduction": "mean over BxCxHxW",
            "lower_bound_penalty": False,
            "validation_fallback": "zero only under inference_mode when raw logits are intentionally unavailable",
        },
        "batch_scaling": "each unscaled loss item is multiplied exactly once by prediction batch size",
    }


def _prepare_metric_tensors(
    preds: Mapping[str, torch.Tensor] | torch.Tensor, batch: Mapping[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_depth = preds["depth"] if isinstance(preds, Mapping) else preds
    if not isinstance(pred_depth, torch.Tensor):
        raise TypeError(f"Stage C depth prediction must be a tensor, got {type(pred_depth).__name__}")
    if pred_depth.ndim != 4 or pred_depth.shape[1] != 1 or tuple(pred_depth.shape[-2:]) != STAGE_C_HEAD_HW:
        raise ValueError(
            "Stage C native depth head shape drift: "
            f"got {tuple(pred_depth.shape)}, expected (B, 1, {STAGE_C_HEAD_HW[0]}, {STAGE_C_HEAD_HW[1]})"
        )
    gt_depth = batch.get("depth")
    if not isinstance(gt_depth, torch.Tensor):
        raise TypeError(f"Stage C metric target must be a tensor, got {type(gt_depth).__name__}")
    gt_depth = gt_depth.to(device)
    if gt_depth.ndim == 3:
        gt_depth = gt_depth.unsqueeze(1)
    if (
        gt_depth.ndim != 4
        or gt_depth.shape[0] != pred_depth.shape[0]
        or gt_depth.shape[1] != 1
        or tuple(gt_depth.shape[-2:]) != NATIVE_HW
    ):
        raise ValueError(
            "Stage C native metric target shape drift: "
            f"got {tuple(gt_depth.shape)}, expected ({pred_depth.shape[0]}, 1, {NATIVE_HW[0]}, {NATIVE_HW[1]})"
        )
    if gt_depth.shape[-2:] != pred_depth.shape[-2:]:
        pred_depth = F.interpolate(pred_depth, size=gt_depth.shape[-2:], mode="bilinear", align_corners=True)
    return pred_depth, gt_depth, gt_depth > 0.001


class StageCCumulativeDepthLoss(DepthLoss26):
    """C2/C3 criterion that retains upstream terms and appends frozen metric terms."""

    def __init__(self, model: torch.nn.Module, lane: str):
        if lane not in STAGE_C_METRIC_LANES:
            raise ValueError(f"StageCCumulativeDepthLoss requires a metric lane, got {lane}")
        actual_sha = _upstream_depth_loss_sha256()
        if actual_sha != UPSTREAM_DEPTH_LOSS_SHA256:
            raise RuntimeError(
                f"Ultralytics DepthLoss26 source drift: got {actual_sha}, expected {UPSTREAM_DEPTH_LOSS_SHA256}"
            )
        super().__init__(model)
        self.stage_c_lane = lane
        self.loss_names = tuple(_loss_definition(lane)["loss_names"])

    def __call__(
        self, preds: Mapping[str, torch.Tensor] | torch.Tensor, batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base_loss, base_items = super().__call__(preds, batch)
        pred_depth, gt_depth, valid = _prepare_metric_tensors(preds, batch, self.device)
        attached_zero = pred_depth.sum() * 0.0
        if not bool(valid.any().item()):
            metric_loss = attached_zero
        else:
            metric_loss = F.smooth_l1_loss(
                pred_depth[valid],
                gt_depth[valid],
                beta=METRIC_SMOOTH_L1_BETA_M,
                reduction="mean",
            )
        metric_loss = metric_loss * METRIC_SMOOTH_L1_WEIGHT
        base_vector = base_loss.reshape(-1)
        if base_vector.numel() == 1:
            # Upstream returns one attached scalar for the <10-valid-pixel case.
            base_vector = torch.stack((base_vector[0], base_vector[0]))
        if base_vector.numel() != 2:
            raise RuntimeError(f"unexpected upstream DepthLoss26 vector shape: {tuple(base_loss.shape)}")
        batch_size = int(pred_depth.shape[0])
        loss_parts = [base_vector, metric_loss.reshape(1) * batch_size]
        loss_items = dict(base_items)
        loss_items["dmetric_loss"] = metric_loss.detach()
        if self.stage_c_lane == "range-penalty":
            if not isinstance(preds, Mapping) or "raw_log_depth" not in preds:
                if torch.is_grad_enabled():
                    raise ValueError("range-penalty requires the repository-owned raw_log_depth training output")
                # Ultralytics' in-training validator executes the EMA head in eval mode, so it intentionally
                # receives decoded depth only. Selection uses the separate Stage-A raw evaluator; keep this
                # bookkeeping entry attached and zero rather than reconstructing raw logits from clamped depth.
                range_loss = attached_zero
            else:
                raw_log_depth = preds["raw_log_depth"]
                expected_raw_shape = (gt_depth.shape[0], 1, *STAGE_C_HEAD_HW)
                if not isinstance(raw_log_depth, torch.Tensor) or tuple(raw_log_depth.shape) != expected_raw_shape:
                    actual_shape = tuple(raw_log_depth.shape) if isinstance(raw_log_depth, torch.Tensor) else None
                    raise ValueError(
                        f"range-penalty raw head shape drift: got {actual_shape}, expected {expected_raw_shape}"
                    )
                range_loss = (
                    F.relu(raw_log_depth - RANGE_PENALTY_LOG_THRESHOLD).mean() * RANGE_PENALTY_WEIGHT
                )
            loss_parts.append(range_loss.reshape(1) * batch_size)
            loss_items["drange_loss"] = range_loss.detach()
        return torch.cat(loss_parts), loss_items


def verify_loss_contract(lane: str) -> dict[str, Any]:
    """Fail closed on vendor drift and record deterministic numeric/gradient probes."""
    actual_sha = _upstream_depth_loss_sha256()
    if actual_sha != UPSTREAM_DEPTH_LOSS_SHA256:
        raise RuntimeError(
            f"Ultralytics DepthLoss26 source drift: got {actual_sha}, expected {UPSTREAM_DEPTH_LOSS_SHA256}"
        )
    residuals = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=torch.float32)
    smooth_values = F.smooth_l1_loss(
        residuals,
        torch.zeros_like(residuals),
        beta=METRIC_SMOOTH_L1_BETA_M,
        reduction="none",
    )
    expected_smooth = torch.tensor([0.0, 0.125, 0.5, 1.5], dtype=torch.float32)
    if not torch.equal(smooth_values, expected_smooth):
        raise RuntimeError(f"metric SmoothL1 numeric probe drift: {smooth_values.tolist()}")
    mask_inputs = torch.tensor([0.0, 0.001, 0.0011, 1.0], dtype=torch.float32)
    mask = mask_inputs > 0.001
    if mask.tolist() != [False, False, True, True]:
        raise RuntimeError(f"metric valid-mask probe drift: {mask.tolist()}")
    saturated_logit = torch.tensor([6.0], dtype=torch.float32, requires_grad=True)
    saturated_depth = torch.exp(straight_through_clamp(saturated_logit))
    saturated_metric = F.smooth_l1_loss(
        saturated_depth,
        torch.ones_like(saturated_depth),
        beta=METRIC_SMOOTH_L1_BETA_M,
        reduction="mean",
    )
    saturated_metric.backward()
    saturated_gradient = float(saturated_logit.grad.item())
    if not math.isfinite(saturated_gradient) or saturated_gradient <= 0.0:
        raise RuntimeError(f"metric STE saturation gradient probe drift: {saturated_gradient}")
    range_logits = torch.tensor(
        [RANGE_PENALTY_LOG_THRESHOLD - 1.0, RANGE_PENALTY_LOG_THRESHOLD + 1.0],
        dtype=torch.float32,
        requires_grad=True,
    )
    range_value = F.relu(range_logits - RANGE_PENALTY_LOG_THRESHOLD).mean()
    range_value.backward()
    if not torch.equal(range_logits.grad, torch.tensor([0.0, 0.5])):
        raise RuntimeError(f"range penalty gradient probe drift: {range_logits.grad.tolist()}")
    return {
        "definition": _loss_definition(lane),
        "probes": {
            "smooth_l1_residuals_m": residuals.tolist(),
            "smooth_l1_values": smooth_values.tolist(),
            "valid_mask_inputs_m": mask_inputs.tolist(),
            "valid_mask": mask.tolist(),
            "saturated_raw_logit": 6.0,
            "saturated_decoded_depth_m": float(saturated_depth.detach().item()),
            "saturated_metric_gradient_nonzero": True,
            "saturated_metric_gradient": saturated_gradient,
            "range_probe_logits": range_logits.detach().tolist(),
            "range_probe_value": float(range_value.detach().item()),
            "range_probe_gradient": range_logits.grad.detach().tolist(),
        },
    }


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
        return {"depth": depth, "raw_log_depth": out}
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
    patched = lane in STAGE_C_STE_LANES
    if patched:
        Depth.forward = _depth_forward_clamp_ste
    try:
        yield {
            "lane": lane,
            "patched": patched,
            "upstream_forward_sha256": source_sha,
            "forward_semantics": "hard clamp [-4,5] then exp",
            "backward_semantics": "identity through clamp" if patched else "official hard-clamp gradient",
            "training_outputs": ["depth", "raw_log_depth"] if patched else ["depth"],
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
            if mode == "train":
                if not isinstance(candidate, Mapping) or set(candidate) != {"depth", "raw_log_depth"}:
                    raise RuntimeError("clamp-STE training output must expose only depth and raw_log_depth")
                if not torch.equal(candidate_tensor, torch.exp(candidate["raw_log_depth"].clamp(-4.0, 5.0))):
                    raise RuntimeError("clamp-STE raw_log_depth does not exactly reconstruct training depth")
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
        "ste_training_outputs": ["depth", "raw_log_depth"],
        "ste_raw_redecode_equal": True,
    }


def _assert_finite_gradients(model: torch.nn.Module) -> None:
    checked = 0
    for name, parameter in unwrap_model(model).named_parameters():
        if parameter.grad is None:
            continue
        checked += 1
        if not bool(torch.isfinite(parameter.grad.detach()).all().item()):
            raise RuntimeError(f"Stage C gradient is non-finite before optimizer step: {name}")
    if checked == 0:
        raise RuntimeError("Stage C optimizer step has no gradients to audit")


def _assert_finite_training_state(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    for label, module in (("model", model), ("EMA", ema_model)):
        checked = 0
        for name, tensor in unwrap_model(module).state_dict().items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                continue
            checked += 1
            if not bool(torch.isfinite(tensor.detach()).all().item()):
                raise RuntimeError(f"Stage C {label} tensor is non-finite after optimizer step: {name}")
        if checked == 0:
            raise RuntimeError(f"Stage C {label} has no floating tensors to audit")
    optimizer_checked = 0
    for state_index, state in optimizer.state_dict().get("state", {}).items():
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                continue
            optimizer_checked += 1
            if not bool(torch.isfinite(tensor.detach()).all().item()):
                raise RuntimeError(f"Stage C optimizer tensor is non-finite after step: {state_index}/{name}")
    if optimizer_checked == 0:
        raise RuntimeError("Stage C optimizer has no populated floating state to audit")


def _audit_checkpoint_serialization_state(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Prove the upstream checkpoint repair and FP16 overflow paths will be no-ops."""
    fp16_max = float(torch.finfo(torch.float16).max)

    def audit_module(label: str, module: torch.nn.Module) -> dict[str, Any]:
        floating_count = 0
        element_count = 0
        max_abs = 0.0
        for name, tensor in unwrap_model(module).state_dict().items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                continue
            floating_count += 1
            element_count += tensor.numel()
            detached = tensor.detach()
            if not bool(torch.isfinite(detached).all().item()):
                raise RuntimeError(f"Stage C {label} tensor is non-finite before checkpoint serialization: {name}")
            tensor_max = float(detached.abs().max().item()) if detached.numel() else 0.0
            max_abs = max(max_abs, tensor_max)
            if tensor_max > fp16_max:
                raise RuntimeError(
                    f"Stage C {label} tensor exceeds FP16 checkpoint range before serialization: "
                    f"{name} max_abs={tensor_max}"
                )
        if floating_count == 0:
            raise RuntimeError(f"Stage C {label} has no floating tensors to audit")
        return {
            "floating_tensor_count": floating_count,
            "element_count": element_count,
            "max_abs": max_abs,
            "finite": True,
            "fp16_representable": True,
        }

    optimizer_floating_count = 0
    optimizer_fp16_count = 0
    optimizer_element_count = 0
    optimizer_max_abs = 0.0
    for state_index, state in optimizer.state_dict().get("state", {}).items():
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                continue
            optimizer_floating_count += 1
            optimizer_element_count += tensor.numel()
            detached = tensor.detach()
            if not bool(torch.isfinite(detached).all().item()):
                raise RuntimeError(
                    f"Stage C optimizer tensor is non-finite before checkpoint serialization: {state_index}/{name}"
                )
            tensor_max = float(detached.abs().max().item()) if detached.numel() else 0.0
            optimizer_max_abs = max(optimizer_max_abs, tensor_max)
            converted_to_fp16 = tensor.dtype == torch.float32 and name not in {"step", "exp_avg_sq"}
            if converted_to_fp16:
                optimizer_fp16_count += 1
                if tensor_max > fp16_max:
                    raise RuntimeError(
                        "Stage C optimizer tensor exceeds FP16 checkpoint range before serialization: "
                        f"{state_index}/{name} max_abs={tensor_max}"
                    )
    if optimizer_floating_count == 0 or optimizer_fp16_count == 0:
        raise RuntimeError("Stage C optimizer has no populated floating FP16 checkpoint state to audit")
    return {
        "fp16_max": fp16_max,
        "model": audit_module("model", model),
        "ema": audit_module("EMA", ema_model),
        "optimizer": {
            "floating_tensor_count": optimizer_floating_count,
            "fp16_converted_tensor_count": optimizer_fp16_count,
            "element_count": optimizer_element_count,
            "max_abs": optimizer_max_abs,
            "finite": True,
            "fp16_representable": True,
        },
        "upstream_repair_required": False,
    }


class StageCTrainer(DepthTrainer):
    """Frozen native trainer with exact update and recovery fail-closed checks."""

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks=None,
        *,
        _stage_c_cache_dir: str | Path | None = None,
        _stage_c_membership: Mapping[str, str] | None = None,
        _stage_c_lane: str | None = None,
        _stage_c_epochs: int | None = None,
    ) -> None:
        custom = dict(overrides or {})
        injected = {
            "_stage_c_cache_dir": _stage_c_cache_dir,
            "_stage_c_membership": _stage_c_membership,
            "_stage_c_lane": _stage_c_lane,
            "_stage_c_epochs": _stage_c_epochs,
        }
        for key, value in injected.items():
            if value is None:
                continue
            if key in custom and custom[key] != value:
                raise ValueError(f"Stage C private override collision for {key}")
            custom[key] = value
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
        self.criterion_audit: dict[str, Any] = {}
        self._criterion_verified = False
        super().__init__(cfg=cfg, overrides=custom, _callbacks=_callbacks)
        if self.ddp:
            raise ValueError("Stage C requires one process and forbids DDP")
        if self.stage_c_lane not in STAGE_C_LANES:
            raise ValueError(f"invalid Stage C trainer lane: {self.stage_c_lane}")
        if self.stage_c_epochs not in STAGE_C_EPOCH_CHOICES:
            raise ValueError(f"invalid Stage C epoch count: {self.stage_c_epochs}")
        self.stage_c_cache_dir.mkdir(parents=True, exist_ok=True)

    def set_model_attributes(self) -> None:
        super().set_model_attributes()
        model = unwrap_model(self.model)
        model.criterion = None
        if self.stage_c_lane in STAGE_C_METRIC_LANES:
            model.criterion = StageCCumulativeDepthLoss(model, self.stage_c_lane)

    def _assert_criterion_contract(self) -> None:
        if self._criterion_verified:
            return
        criterion = getattr(unwrap_model(self.model), "criterion", None)
        if self.stage_c_lane in STAGE_C_METRIC_LANES:
            if not isinstance(criterion, StageCCumulativeDepthLoss) or criterion.stage_c_lane != self.stage_c_lane:
                raise RuntimeError(f"Stage C {self.stage_c_lane} custom criterion was not installed")
        elif type(criterion) is not DepthLoss26:
            raise RuntimeError(f"Stage C {self.stage_c_lane} must use the exact upstream DepthLoss26 criterion")
        expected_names = tuple(_loss_definition(self.stage_c_lane)["loss_names"])
        if tuple(getattr(criterion, "loss_names", ())) != expected_names:
            raise RuntimeError(f"Stage C {self.stage_c_lane} criterion loss-name drift")
        self.criterion_audit = {
            "class": type(criterion).__name__,
            "loss_names": list(expected_names),
            "stage_c_lane": getattr(criterion, "stage_c_lane", None),
            "verified": True,
        }
        self._criterion_verified = True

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
        self._assert_criterion_contract()
        if self.ema is None:
            raise RuntimeError("Stage C EMA is missing")
        before = int(self.ema.updates)
        if before != self.optimizer_update_count:
            raise RuntimeError(f"optimizer/EMA drift before update: {self.optimizer_update_count}/{before}")
        _assert_finite_gradients(self.model)
        super().optimizer_step()
        _assert_finite_training_state(self.model, self.ema.ema, self.optimizer)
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
        serialization_audit = _audit_checkpoint_serialization_state(self.model, self.ema.ema, self.optimizer)
        saved = super().save_model()
        epoch_path = self.wdir / f"epoch{self.epoch}.pt"
        if not epoch_path.is_file():
            raise RuntimeError(f"Stage C epoch checkpoint is missing: {epoch_path}")
        self.epoch_records.append(
            {
                "epoch_zero_based": self.epoch,
                "optimizer_updates": self.optimizer_update_count,
                "ema_updates": int(self.ema.updates),
                "serialization_audit": serialization_audit,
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
    if device != "0":
        raise ValueError(f"Stage C requires frozen CUDA device 0, got {device!r}")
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


def _bind_stage_c_trainer(overrides: Mapping[str, Any]) -> tuple[Callable[..., StageCTrainer], dict[str, Any]]:
    """Keep repository-private metadata out of Ultralytics' public train config.

    ``YOLO.train`` validates every keyword against ``DEFAULT_CFG`` before it
    constructs the trainer.  Stage-C's cache/membership/lane/epoch values are
    intentionally private to :class:`StageCTrainer`, so bind them on the
    trainer factory and pass only public Ultralytics arguments through
    ``YOLO.train``.
    """
    public = dict(overrides)
    private: dict[str, Any] = {}
    for key in STAGE_C_PRIVATE_OVERRIDE_KEYS:
        if key not in public:
            raise ValueError(f"Stage C training overrides missing private key {key}")
        private[key] = public.pop(key)
    trainer_factory = partial(StageCTrainer, **private)
    return trainer_factory, public


def _environment() -> dict[str, Any]:
    import ultralytics

    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        # ``torch.__version__`` is a ``TorchVersion`` (a ``str`` subclass) in
        # current PyTorch releases.  Normalize runtime metadata to exact JSON
        # scalar types before the type-sensitive manifest validator sees it.
        "torch": str(torch.__version__),
        "torch_cuda": None if torch.version.cuda is None else str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_devices": [str(torch.cuda.get_device_name(index)) for index in range(torch.cuda.device_count())],
        "ultralytics": str(ultralytics.__version__),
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
    if getattr(checkpoint["ema"], "criterion", None) is not None:
        raise RuntimeError(f"Stage C checkpoint persisted a training-only criterion: {path}")
    from ultralytics.nn.modules.head import Depth

    heads = [module for module in checkpoint["ema"].modules() if isinstance(module, Depth)]
    if len(heads) != 1 or "forward" in vars(heads[0]):
        raise RuntimeError(f"Stage C checkpoint persisted a dynamic forward patch: {path}")
    report = inspect_checkpoint(path)
    if report["cal_a"] != 1.0 or report["cal_b"] != 0.0:
        raise RuntimeError(f"Stage C checkpoint calibration drift: {path}")
    return {
        **report,
        "updates": expected_updates,
        "expected_epoch_zero_based": epoch,
        "criterion_none": True,
        "dynamic_forward_none": True,
    }


def _verify_clean_checkpoint_load(path: Path) -> dict[str, Any]:
    """Load one checkpoint with site ``.pth`` processing disabled and no repository importer."""
    site_packages = Path(torch.__file__).resolve().parent.parent
    program = """
import importlib.util
import json
import sys

sys.path.append(sys.argv[2])
import torch
if importlib.util.find_spec('tinymonodepth') is not None:
    raise SystemExit(2)
checkpoint = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
ema = checkpoint.get('ema')
if ema is None or getattr(ema, 'criterion', None) is not None:
    raise SystemExit(3)
from ultralytics.nn.modules.head import Depth
heads = [module for module in ema.modules() if isinstance(module, Depth)]
if len(heads) != 1 or 'forward' in vars(heads[0]):
    raise SystemExit(4)
print(json.dumps({
    'loaded': True,
    'criterion_none': True,
    'dynamic_forward_none': True,
    'head_count': 1,
    'repository_importable': False,
    'site_pth_processed': False,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(path.resolve()), str(site_packages)],
        check=True,
        capture_output=True,
        text=True,
        cwd="/tmp",
    )
    payload = json.loads(completed.stdout)
    expected = {
        "loaded": True,
        "criterion_none": True,
        "dynamic_forward_none": True,
        "head_count": 1,
        "repository_importable": False,
        "site_pth_processed": False,
    }
    if payload != expected:
        raise RuntimeError(f"Stage C clean checkpoint load proof drift: {payload}")
    return {**payload, "path": str(path.resolve()), "sha256": sha256_file(path)}


def _audit_results_csv(path: Path, lane: str, epochs: int) -> dict[str, Any]:
    """Bind the complete per-epoch loss history and exact lane-specific loss columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Stage C results.csv is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    required = [f"train/{name}" for name in _loss_definition(lane)["loss_names"]]
    custom_columns = {"train/dmetric_loss", "train/drange_loss"}
    expected_custom = set(required) & custom_columns
    observed_custom = set(columns) & custom_columns
    if len(rows) != epochs or not {"epoch", "time", *required}.issubset(columns):
        raise ValueError(f"Stage C {lane} results.csv row/column drift")
    if observed_custom != expected_custom:
        raise ValueError(f"Stage C {lane} custom loss-column drift: {sorted(observed_custom)}")
    epoch_values = [int(float(row["epoch"])) for row in rows]
    if epoch_values != list(range(1, epochs + 1)):
        raise ValueError(f"Stage C {lane} results.csv epoch drift: {epoch_values}")
    summaries = {}
    for column in required:
        values = [float(row[column]) for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Stage C {lane} results.csv non-finite values in {column}")
        summaries[column] = {"first": values[0], "last": values[-1], "min": min(values), "max": max(values)}
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "row_count": len(rows),
        "columns": columns,
        "required_loss_columns": required,
        "loss_summaries": summaries,
    }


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
            "true_head_finite_count": scene_head["finite_count"],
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
        "true_head_finite_count": head["finite_count"],
        "true_head_total_count": head["total_count"],
        "true_head_ge_5_fraction": head["ge_5_fraction"],
        "border32_sae_contribution": border32["sae_contribution"],
        "border32_sse_contribution": border32["sse_contribution"],
        "per_scene": scenes,
    }


def _validated_gate_rows(
    rows: Sequence[Mapping[str, Any]], expected_epoch_count: int
) -> dict[int, Mapping[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Stage C curve rows must be a JSON array")
    by_epoch: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not _is_exact_int(row.get("epoch"), row.get("epoch", -1)):
            raise ValueError("Stage C curve epoch must be an integer")
        epoch = row["epoch"]
        if epoch in by_epoch:
            raise ValueError(f"Stage C curve duplicate epoch: {epoch}")
        by_epoch[epoch] = row
    expected_epochs = set(range(expected_epoch_count))
    if len(rows) != expected_epoch_count or set(by_epoch) != expected_epochs:
        raise ValueError(f"Stage C curve epoch set drift: {sorted(by_epoch)}")
    for epoch, row in by_epoch.items():
        for key in ("epe_m", "rmse_m", "scale_ratio", "coverage", "pred_gt_8m_fraction"):
            value = row.get(key)
            if not _is_finite_json_number(value):
                raise ValueError(f"Stage C epoch {epoch} has non-finite {key}")
        if not _is_exact_int(row.get("image_count"), SOURCE_COUNTS["val"]):
            raise ValueError(f"Stage C epoch {epoch} validation count drift")
        if not _is_exact_int(row.get("pixel_count"), SOURCE_VALID_PIXEL_COUNT):
            raise ValueError(f"Stage C epoch {epoch} valid-pixel count drift")
        head_total = row.get("true_head_total_count")
        head_finite = row.get("true_head_finite_count")
        head_ge_5 = row.get("true_head_ge_5_count")
        if not _is_exact_int(head_total, SOURCE_TRUE_HEAD_TOTAL_COUNT):
            raise ValueError(f"Stage C epoch {epoch} true-head denominator drift")
        if not _is_exact_int(head_finite, SOURCE_TRUE_HEAD_TOTAL_COUNT):
            raise ValueError(f"Stage C epoch {epoch} true-head non-finite logits: {head_finite}/{head_total}")
        if type(head_ge_5) is not int or head_ge_5 < 0 or head_ge_5 > head_finite:
            raise ValueError(f"Stage C epoch {epoch} true-head saturation count drift")
        scenes = row.get("per_scene")
        if not isinstance(scenes, Mapping) or set(scenes) != set(SOURCE_SCENE_COUNTS["val"]):
            raise ValueError(f"Stage C epoch {epoch} true-head scene set drift")
        scene_total_sum = 0
        scene_finite_sum = 0
        for scene, image_count in SOURCE_SCENE_COUNTS["val"].items():
            scene_report = scenes[scene]
            expected_total = image_count * STAGE_C_HEAD_HW[0] * STAGE_C_HEAD_HW[1]
            if not isinstance(scene_report, Mapping):
                raise ValueError(f"Stage C epoch {epoch} true-head scene report drift: {scene}")
            scene_total = scene_report.get("true_head_total_count")
            scene_finite = scene_report.get("true_head_finite_count")
            scene_ge_5 = scene_report.get("true_head_ge_5_count")
            if (
                not _is_exact_int(scene_report.get("image_count"), image_count)
                or not _is_exact_int(scene_total, expected_total)
                or not _is_exact_int(scene_finite, expected_total)
                or type(scene_ge_5) is not int
                or not 0 <= scene_ge_5 <= scene_finite
                or not all(
                    _is_finite_json_number(scene_report.get(key))
                    for key in ("epe_m", "rmse_m", "scale_ratio", "pred_gt_8m_fraction")
                )
            ):
                raise ValueError(f"Stage C epoch {epoch} true-head scene finite/count drift: {scene}")
            scene_total_sum += scene_total
            scene_finite_sum += scene_finite
        if (scene_total_sum, scene_finite_sum) != (head_total, head_finite):
            raise ValueError(f"Stage C epoch {epoch} true-head scene/global finite aggregation drift")
    return by_epoch


def evaluate_five_epoch_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_epoch = _validated_gate_rows(rows, STAGE_C_EPOCHS)
    final = by_epoch[STAGE_C_EPOCHS - 1]
    epe_improvement = 1.0 - float(final["epe_m"]) / BASELINE["epe_m"]
    rmse_improvement = 1.0 - float(final["rmse_m"]) / BASELINE["rmse_m"]
    checks = {
        "raw_epe_improvement_ge_10pct": epe_improvement >= FIVE_EPOCH_EPE_IMPROVEMENT_MIN,
        "raw_rmse_improvement_ge_30pct": rmse_improvement >= FIVE_EPOCH_RMSE_IMPROVEMENT_MIN,
        "finite_positive_coverage_100pct": _is_exact_float(final["coverage"], 1.0),
        "invalid_nonfinite_count_zero": _is_exact_int(final["invalid_nonfinite_count"], 0),
        "invalid_nonpositive_count_zero": _is_exact_int(final["invalid_nonpositive_count"], 0),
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
        scene: report.get("image_count")
        for scene, report in actual_scenes.items()
        if isinstance(report, Mapping)
    }
    checks = {
        "raw_epe_le_2p75m": float(final["epe_m"]) <= TWENTY_EPOCH_EPE_MAX_M,
        "raw_rmse_le_7p71m": float(final["rmse_m"]) <= TWENTY_EPOCH_RMSE_MAX_M,
        "finite_positive_coverage_100pct": _is_exact_float(final["coverage"], 1.0),
        "invalid_nonfinite_count_zero": _is_exact_int(final["invalid_nonfinite_count"], 0),
        "invalid_nonpositive_count_zero": _is_exact_int(final["invalid_nonpositive_count"], 0),
        "validation_scenes_complete": _strict_json_equal(scene_counts, expected_scenes),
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


def _is_exact_int(value: Any, expected: int) -> bool:
    """Return true only for a JSON integer, not a float or boolean coercion."""
    return type(value) is int and value == expected


def _is_exact_bool(value: Any, expected: bool) -> bool:
    """Return true only for a JSON boolean, not an integer coercion."""
    return type(value) is bool and value is expected


def _is_exact_float(value: Any, expected: float) -> bool:
    """Return true only for a JSON floating-point value."""
    return type(value) is float and value == expected


def _is_json_number(value: Any) -> bool:
    """Return true for JSON numbers while excluding Python's bool subtype."""
    return type(value) in (int, float)


def _is_finite_json_number(value: Any) -> bool:
    return _is_json_number(value) and math.isfinite(float(value))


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
    trusted_core = _trusted_core(trusted_source_identity)
    if _strict_json_equal(source, trusted_core):
        return
    legacy = trusted_source_identity.get("_legacy_source_identities", {})
    if isinstance(legacy, Mapping) and any(_strict_json_equal(source, identity) for identity in legacy.values()):
        return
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
        not isinstance(environment.get("python"), str)
        or not environment["python"].startswith("3.12.3 ")
        or not isinstance(environment.get("executable"), str)
        or not environment["executable"].endswith("/.venv/bin/python")
        or not isinstance(environment.get("platform"), str)
        or not environment["platform"].startswith("Linux-")
        or not _strict_json_equal(environment.get("torch"), "2.13.0+cu130")
        or not _strict_json_equal(environment.get("torch_cuda"), "13.0")
        or not _is_exact_bool(environment.get("cuda_available"), True)
        or not _strict_json_equal(environment.get("cuda_devices"), ["NVIDIA GeForce RTX 5090 D v2"])
        or not _strict_json_equal(environment.get("ultralytics"), "8.4.130")
    ):
        raise ValueError(f"Stage C {expected_lane} frozen environment drift")


def _validate_source_audit(manifest: Mapping[str, Any], expected_lane: str) -> None:
    source_audit = manifest.get("source_audit", {})
    if (
        not _is_exact_int(source_audit.get("schema_version"), 1)
        or not _strict_json_equal(source_audit.get("data_yaml_sha256"), SOURCE_DATA_YAML_SHA256)
        or not _strict_json_equal(source_audit.get("dataset_identity_sha256"), SOURCE_DATASET_IDENTITY_SHA256)
        or not _is_exact_bool(source_audit.get("test_split_opened"), False)
        or not _is_exact_int(source_audit.get("train_val_overlap"), 0)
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
            or not _is_exact_int(report.get("count"), SOURCE_COUNTS[split])
            or not _strict_json_equal(report.get("list_sha256"), expected_list_sha[split])
            or not _strict_json_equal(report.get("membership_sha256"), expected_membership_sha[split])
            or not _strict_json_equal(report.get("scene_counts"), SOURCE_SCENE_COUNTS[split])
            or not isinstance(report.get("list"), str)
        ):
            raise ValueError(f"Stage C {expected_lane} {split} split identity drift")


def _validate_effective_overrides(manifest: Mapping[str, Any], expected_lane: str, epochs: int = 20) -> None:
    overrides = manifest.get("effective_overrides", {})
    static = _frozen_training_override_values(epochs)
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
    if not _strict_json_equal({key: overrides.get(key) for key in static}, static):
        raise ValueError(f"Stage C {expected_lane} frozen optimization override drift")
    source_audit = manifest["source_audit"]
    project = overrides.get("project")
    cache_dir = overrides.get("_stage_c_cache_dir")
    if (
        not _strict_json_equal(overrides.get("data"), source_audit.get("data_yaml"))
        or not _strict_json_equal(overrides.get("device"), "0")
        or not _strict_json_equal(overrides.get("name"), "train")
        or not isinstance(project, str)
        or not project
        or not isinstance(cache_dir, str)
        or not _strict_json_equal(str(Path(cache_dir).parent), str(Path(project)))
        or not _strict_json_equal(Path(cache_dir).name, "cache")
        or not _strict_json_equal(
            overrides.get("_stage_c_membership"),
            {"train": SOURCE_TRAIN_MEMBERSHIP_SHA256, "val": SOURCE_VAL_MEMBERSHIP_SHA256},
        )
        or not _strict_json_equal(overrides.get("_stage_c_lane"), expected_lane)
        or not _is_exact_int(overrides.get("_stage_c_epochs"), epochs)
    ):
        raise ValueError(f"Stage C {expected_lane} dynamic override drift")


def _validate_forward_contracts(manifest: Mapping[str, Any], expected_lane: str) -> None:
    patched = expected_lane in STAGE_C_STE_LANES
    expected_lane_contract = {
        "lane": expected_lane,
        "patched": patched,
        "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
        "forward_semantics": "hard clamp [-4,5] then exp",
        "backward_semantics": "identity through clamp" if patched else "official hard-clamp gradient",
        "training_outputs": ["depth", "raw_log_depth"] if patched else ["depth"],
    }
    if not _strict_json_equal(manifest.get("lane_contract"), expected_lane_contract):
        raise ValueError(f"Stage C {expected_lane} lane execution contract drift")
    forward = manifest.get("forward_gradient_contract", {})
    expected_probe = {
        "upstream_forward_sha256": UPSTREAM_DEPTH_FORWARD_SHA256,
        "gradient_probe_inputs": [-5.0, 0.0, 6.0],
        "official_gradient": [0.0, 1.0, 0.0],
        "straight_through_gradient": [1.0, 1.0, 1.0],
        "ste_training_outputs": ["depth", "raw_log_depth"],
        "ste_raw_redecode_equal": True,
    }
    if not _strict_json_equal({key: forward.get(key) for key in expected_probe}, expected_probe):
        raise ValueError(f"Stage C {expected_lane} gradient proof drift")
    comparisons = forward.get("comparisons")
    if not isinstance(comparisons, Mapping) or set(comparisons) != {"train", "eval"}:
        raise ValueError(f"Stage C {expected_lane} forward comparison set drift")
    expected_comparison = {"torch_equal": True, "max_abs_diff": 0.0, "shape": [1, 1, 88, 160]}
    if any(not _strict_json_equal(comparisons[mode], expected_comparison) for mode in ("train", "eval")):
        raise ValueError(f"Stage C {expected_lane} forward equality proof drift")


def _validate_loss_contract(manifest: Mapping[str, Any], expected_lane: str) -> None:
    expected = verify_loss_contract(expected_lane)
    if not _strict_json_equal(manifest.get("loss_contract"), expected):
        raise ValueError(f"Stage C {expected_lane} loss contract/probe drift")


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
        "loss_contract_probes": manifest.get("loss_contract", {}).get("probes"),
    }


def _matched_training_fingerprint(fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    """Return the matched-run contract without the independently verified source commit."""
    return {key: value for key, value in fingerprint.items() if key != "source_code"}


def _validate_run_manifest(
    manifest: Mapping[str, Any],
    curve: Mapping[str, Any],
    expected_lane: str,
    trusted_source_identity: Mapping[str, Any],
    epochs: int,
    *,
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    if epochs not in STAGE_C_EPOCH_CHOICES:
        raise ValueError(f"unsupported Stage C validation epoch count: {epochs}")
    # A Revision-8 candidate may compare against a Revision-7 ancestor.  Add
    # that immutable Git identity to the verifier's trust set before checking
    # the manifest and its recursively bound predecessor decision.
    effective_trust = _augment_trusted_source_identity(trusted_source_identity, [manifest])
    _validate_source_identity(manifest, expected_lane, effective_trust)
    _validate_environment(manifest, expected_lane)
    _validate_source_audit(manifest, expected_lane)
    _validate_effective_overrides(manifest, expected_lane, epochs)
    _validate_forward_contracts(manifest, expected_lane)
    _validate_loss_contract(manifest, expected_lane)

    decision_stack = _decision_stack or frozenset()
    # These lineage fields are part of the v1 manifest schema on every lane.
    # Keep an explicit presence check so a missing key cannot be silently
    # treated as the same thing as an intentional JSON ``null``.
    for field in ("five_epoch_prerequisite", "reference_prerequisite"):
        if field not in manifest:
            raise ValueError(f"Stage C {expected_lane} manifest missing {field} field")
    prerequisite = manifest.get("five_epoch_prerequisite")
    reference_prerequisite = manifest.get("reference_prerequisite")
    diagnostic_prerequisite = manifest.get("diagnostic_five_epoch_prerequisite")
    direct_20_authorization = manifest.get("direct_20_authorization")
    direct_20_enabled = False
    if direct_20_authorization is not None:
        if expected_lane != "metric-loss" or epochs != 20:
            raise ValueError(f"Stage C {expected_lane} direct-20 authorization is out of scope")
        predecessor_summary = manifest.get("predecessor_decision")
        predecessor_commit = predecessor_summary.get("source_commit") if isinstance(predecessor_summary, Mapping) else None
        if not isinstance(predecessor_commit, str):
            raise ValueError("Stage C direct-20 authorization predecessor source commit is missing")
        expected_direct = _direct_20_authorization(manifest["source_code"]["commit"], predecessor_commit)
        if not _strict_json_equal(direct_20_authorization, expected_direct):
            raise ValueError("Stage C direct-20 authorization marker drift")
        direct_20_enabled = True
    verified_prerequisite: dict[str, Any] | None = None
    verified_reference_prerequisite: dict[str, Any] | None = None
    verified_diagnostic_prerequisite: dict[str, Any] | None = None

    # ``reference_only`` is deliberately an explicit, typed marker.  It is
    # valid only for the C1 (clamp-STE) 20-epoch extension and is not the same
    # state as the C3 diagnostic-only route.
    if "reference_only" not in manifest or not isinstance(manifest.get("reference_only"), bool):
        raise ValueError(f"Stage C {expected_lane} reference-only marker drift")
    reference_only = manifest["reference_only"]

    prerequisite_keys = {
        "path",
        "sha256",
        "candidate_lane",
        "predecessor_lane",
        "source_commit",
        "passed",
        "advance_to_20_epochs",
    }

    def _verify_normal_five_prerequisite() -> None:
        nonlocal verified_prerequisite
        if (
            not isinstance(prerequisite, Mapping)
            or set(prerequisite) != prerequisite_keys
            or not isinstance(prerequisite.get("path"), str)
            or not _is_sha256(prerequisite.get("sha256"))
            or not _strict_json_equal(prerequisite.get("candidate_lane"), expected_lane)
            or not _strict_json_equal(prerequisite.get("predecessor_lane"), STAGE_C_PREDECESSOR[expected_lane])
            or not _strict_json_equal(prerequisite.get("source_commit"), manifest["source_code"]["commit"])
            or not _is_exact_bool(prerequisite.get("passed"), True)
            or not _is_exact_bool(prerequisite.get("advance_to_20_epochs"), True)
        ):
            raise ValueError(f"Stage C {expected_lane} 5-epoch prerequisite drift")
        verified_prerequisite = verify_five_epoch_prerequisite(
            prerequisite["path"],
            candidate_lane=expected_lane,
            trusted_source_identity=effective_trust,
            _decision_stack=decision_stack,
        )
        if not _strict_json_equal(prerequisite, verified_prerequisite):
            raise ValueError(f"Stage C {expected_lane} 5-epoch prerequisite content drift")

    # A non-control 20-epoch run normally requires a passed 5-epoch gate.
    # C1 has one narrowly-scoped exception: a failed but absolutely eligible
    # C1-5 decision can be used only as a reference extension.  The two
    # prerequisite forms are mutually exclusive and all other epochs/lanes
    # reject them.
    requires_prerequisite = epochs == 20 and expected_lane != "control"
    diagnostic_extension = bool(
        requires_prerequisite
        and expected_lane == "range-penalty"
        and diagnostic_prerequisite is not None
    )
    if diagnostic_extension:
        if prerequisite is not None or reference_prerequisite is not None or reference_only or direct_20_enabled:
            raise ValueError("Stage C diagnostic 5-to-20 extension cannot carry another launch authority")
        if not isinstance(diagnostic_prerequisite, Mapping):
            raise ValueError("Stage C diagnostic five-epoch prerequisite is not an object")
        verified_diagnostic_prerequisite = verify_diagnostic_five_epoch_prerequisite(
            diagnostic_prerequisite.get("path", ""),
            trusted_source_identity=effective_trust,
            _decision_stack=decision_stack,
        )
        if not _strict_json_equal(diagnostic_prerequisite, verified_diagnostic_prerequisite):
            raise ValueError("Stage C diagnostic five-epoch prerequisite content drift")
    elif requires_prerequisite and expected_lane == "clamp-ste" and reference_only:
        if prerequisite is not None:
            raise ValueError("Stage C clamp-ste reference-only run cannot carry five-epoch prerequisite")
        if (
            not isinstance(reference_prerequisite, Mapping)
            or set(reference_prerequisite)
            != {
                "path",
                "sha256",
                "candidate_lane",
                "predecessor_lane",
                "source_commit",
                "passed",
                "selected_candidate",
                "reference_extension_authorized",
                "candidate_absolute_eligibility",
                "next_lane",
                "next_epochs",
                "transition_kind",
            }
            or not isinstance(reference_prerequisite.get("path"), str)
            or not _is_sha256(reference_prerequisite.get("sha256"))
            or not _strict_json_equal(reference_prerequisite.get("candidate_lane"), "clamp-ste")
            or not _strict_json_equal(reference_prerequisite.get("predecessor_lane"), "control")
            or not _strict_json_equal(reference_prerequisite.get("source_commit"), manifest["source_code"]["commit"])
            or not _is_exact_bool(reference_prerequisite.get("passed"), False)
            or reference_prerequisite.get("selected_candidate") is not None
            or not _is_exact_bool(reference_prerequisite.get("reference_extension_authorized"), True)
            or not _is_exact_bool(reference_prerequisite.get("candidate_absolute_eligibility"), True)
            or not _strict_json_equal(reference_prerequisite.get("next_lane"), "clamp-ste")
            or not _is_exact_int(reference_prerequisite.get("next_epochs"), 20)
            or not _strict_json_equal(reference_prerequisite.get("transition_kind"), "reference-extension")
        ):
            raise ValueError("Stage C clamp-ste reference prerequisite drift")
        verified_reference_prerequisite = verify_reference_prerequisite(
            reference_prerequisite["path"],
            trusted_source_identity=effective_trust,
            _decision_stack=decision_stack,
        )
        if not _strict_json_equal(reference_prerequisite, verified_reference_prerequisite):
            raise ValueError("Stage C clamp-ste reference prerequisite content drift")
    elif requires_prerequisite and not direct_20_enabled:
        if reference_prerequisite is not None:
            raise ValueError(f"Stage C {expected_lane} has an unexpected reference prerequisite")
        if reference_only:
            raise ValueError(f"Stage C {expected_lane} reference-only mode is unsupported")
        _verify_normal_five_prerequisite()
    else:
        if prerequisite is not None:
            raise ValueError(f"Stage C {expected_lane} has an unexpected 5-epoch prerequisite")
        if reference_prerequisite is not None:
            raise ValueError(f"Stage C {expected_lane} has an unexpected reference prerequisite")
        if reference_only:
            raise ValueError(f"Stage C {expected_lane} reference-only mode is unsupported")
        if direct_20_enabled and (prerequisite is not None or reference_prerequisite is not None or reference_only):
            raise ValueError("Stage C direct-20 authorization cannot carry another launch authority")
        if diagnostic_prerequisite is not None:
            raise ValueError(f"Stage C {expected_lane} has an unexpected diagnostic five-epoch prerequisite")

    if expected_lane == "clamp-ste" and epochs == 20 and not reference_only:
        # The ordinary C1-20 path is the only place where a normal passed
        # five-epoch prerequisite is accepted.  The helper above also keeps
        # this explicit for readers and future schema changes.
        if verified_prerequisite is None:
            _verify_normal_five_prerequisite()

    predecessor = manifest.get("predecessor_decision")
    verified_predecessor: dict[str, Any] | None = None
    requires_predecessor = expected_lane in {"metric-loss", "range-penalty"}
    if requires_predecessor:
        if not isinstance(predecessor, Mapping):
            raise ValueError(f"Stage C {expected_lane} predecessor decision is missing")
        verified_predecessor = verify_predecessor_decision(
            predecessor.get("path", ""),
            current_lane=expected_lane,
            current_epochs=epochs,
            trusted_source_identity=effective_trust,
            _decision_stack=decision_stack,
        )
        if not _strict_json_equal(predecessor, verified_predecessor):
            raise ValueError(f"Stage C {expected_lane} predecessor decision content drift")
        if epochs == 20 and _is_exact_bool(verified_predecessor.get("diagnostic_only"), True):
            raise ValueError(f"Stage C {expected_lane} 20-epoch run cannot use diagnostic-only predecessor")
    elif predecessor is not None:
        raise ValueError(f"Stage C {expected_lane} has an unexpected predecessor decision")

    expected_diagnostic_only = bool(
        expected_lane == "range-penalty"
        and epochs == 5
        and verified_predecessor is not None
        and verified_predecessor.get("diagnostic_only") is True
    )
    # Every completed run must carry the derived marker explicitly.  Treating
    # a missing field as ``False`` would let an older/hand-written manifest
    # masquerade as a non-diagnostic lane and bypass the revision-6 lineage
    # state machine.
    if (
        "diagnostic_only" not in manifest
        or not isinstance(manifest.get("diagnostic_only"), bool)
        or manifest["diagnostic_only"] is not expected_diagnostic_only
    ):
        raise ValueError(f"Stage C {expected_lane} diagnostic-only marker drift")

    training = manifest.get("training_contract", {})
    expected_updates_per_epoch = math.ceil(SOURCE_COUNTS["train"] / STAGE_C_BATCH)
    expected_updates = epochs * expected_updates_per_epoch
    expected_training = {
        "lane": expected_lane,
        "native_hw": list(NATIVE_HW),
        "train_rows": SOURCE_COUNTS["train"],
        "val_rows": SOURCE_COUNTS["val"],
        "test_split_opened": False,
        "epochs": epochs,
        "batch": STAGE_C_BATCH,
        "nbs": STAGE_C_NBS,
        "accumulate": 1,
        "updates_per_epoch": expected_updates_per_epoch,
        "optimizer_updates": expected_updates,
        "automatic_calibration": False,
        "oom_auto_batch": False,
        "nan_recovery": False,
    }
    if not _strict_json_equal(training, expected_training):
        raise ValueError(f"Stage C {expected_lane} {epochs}-epoch training contract drift")
    source_checkpoint = manifest.get("source_checkpoint", {})
    if (
        not _strict_json_equal(source_checkpoint.get("sha256"), OFFICIAL_PT_SHA256)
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
    if not _strict_json_equal(calibration_reset, expected_calibration_reset):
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
        not _strict_json_equal({key: step0.get(key) for key in expected_step0}, expected_step0)
        or not _is_sha256(step0.get("sha256"))
        or not isinstance(step0.get("path"), str)
        or type(step0.get("size_bytes")) is not int
        or step0.get("size_bytes") <= 0
        or not _strict_json_equal(step0.get("ultralytics_version"), "8.4.56")
    ):
        raise ValueError(f"Stage C {expected_lane} step0 semantics drift")
    step0_args = step0.get("train_args", {})
    if (
        not _strict_json_equal(step0_args.get("model"), source_checkpoint.get("path"))
        or not _strict_json_equal(step0_args.get("task"), "depth")
        or not _is_exact_int(step0_args.get("imgsz"), 768)
        or not _is_exact_bool(step0_args.get("single_cls"), False)
        or not isinstance(step0_args.get("data"), str)
    ):
        raise ValueError(f"Stage C {expected_lane} step0 source metadata drift")

    trainer = manifest.get("trainer", {})
    if (
        not _is_exact_int(trainer.get("epoch_zero_based"), epochs - 1)
        or not _is_exact_int(trainer.get("pipeline_build_count"), 1)
        or not _is_exact_int(trainer.get("optimizer_updates"), expected_updates)
        or not _is_exact_int(trainer.get("ema_updates"), expected_updates)
    ):
        raise ValueError(f"Stage C {expected_lane} trainer completion drift")
    expected_criterion = {
        "class": "StageCCumulativeDepthLoss" if expected_lane in STAGE_C_METRIC_LANES else "DepthLoss26",
        "loss_names": _loss_definition(expected_lane)["loss_names"],
        "stage_c_lane": expected_lane if expected_lane in STAGE_C_METRIC_LANES else None,
        "verified": True,
    }
    if not _strict_json_equal(trainer.get("criterion_audit"), expected_criterion):
        raise ValueError(f"Stage C {expected_lane} criterion audit drift")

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
            or not _is_exact_int(report.get("count"), SOURCE_COUNTS[split])
            or not _is_exact_int(report.get("batch"), STAGE_C_BATCH)
            or not _is_exact_int(report.get("batches"), expected_batches)
            or not _is_exact_bool(report.get("drop_last"), False)
            or not _is_exact_bool(report.get("augment"), False)
            or not _is_exact_bool(report.get("rect"), False)
            or not _strict_json_equal(report.get("membership_sha256"), expected_memberships[split])
            or not isinstance(report.get("label_cache"), str)
            or not _is_sha256(report.get("label_cache_sha256"))
        ):
            raise ValueError(f"Stage C {expected_lane} {split} loader audit drift")

    checkpoints = manifest.get("checkpoints", [])
    epoch_records = trainer.get("epoch_records", [])
    rows = curve.get("rows", [])
    if (
        not isinstance(checkpoints, list)
        or len(checkpoints) != epochs
        or not all(isinstance(item, Mapping) for item in checkpoints)
        or not isinstance(epoch_records, list)
        or len(epoch_records) != epochs
        or not all(isinstance(item, Mapping) for item in epoch_records)
        or not isinstance(rows, list)
        or len(rows) != epochs
        or not all(isinstance(item, Mapping) for item in rows)
    ):
        raise ValueError(f"Stage C {expected_lane} checkpoint set drift")
    frozen_checkpoint_args = _frozen_training_override_values(epochs)
    overrides = manifest["effective_overrides"]
    for epoch in range(epochs):
        expected_epoch_updates = (epoch + 1) * expected_updates_per_epoch
        checkpoint = checkpoints[epoch]
        record = epoch_records[epoch]
        row = rows[epoch]
        checkpoint_path = checkpoint.get("path")
        checkpoint_sha = checkpoint.get("sha256")
        if (
            not _is_exact_int(checkpoint.get("expected_epoch_zero_based"), epoch)
            or not _is_exact_int(checkpoint.get("epoch"), epoch)
            or not _is_exact_int(checkpoint.get("updates"), expected_epoch_updates)
            or not _strict_json_equal(checkpoint.get("task"), "depth")
            or not _is_exact_float(checkpoint.get("cal_a"), 1.0)
            or not _is_exact_float(checkpoint.get("cal_b"), 0.0)
            or not _is_exact_bool(checkpoint.get("criterion_none"), True)
            or not _is_exact_bool(checkpoint.get("dynamic_forward_none"), True)
            or not _strict_json_equal(checkpoint.get("ultralytics_version"), "8.4.130")
            or type(checkpoint.get("size_bytes")) is not int
            or checkpoint.get("size_bytes") <= 0
            or not isinstance(checkpoint_path, str)
            or not _is_sha256(checkpoint_sha)
        ):
            raise ValueError(f"Stage C {expected_lane} checkpoint {epoch} identity drift")
        checkpoint_args = checkpoint.get("train_args", {})
        if (
            not _strict_json_equal(
                {key: checkpoint_args.get(key) for key in frozen_checkpoint_args}, frozen_checkpoint_args
            )
            or not _strict_json_equal(checkpoint_args.get("data"), overrides.get("data"))
            or not _strict_json_equal(checkpoint_args.get("device"), overrides.get("device"))
            or not _strict_json_equal(checkpoint_args.get("project"), overrides.get("project"))
            or not _strict_json_equal(checkpoint_args.get("name"), "train")
        ):
            raise ValueError(f"Stage C {expected_lane} checkpoint {epoch} train args drift")
        serialization_audit = record.get("serialization_audit")
        if (
            not isinstance(serialization_audit, Mapping)
            or set(serialization_audit) != {"fp16_max", "model", "ema", "optimizer", "upstream_repair_required"}
            or not _is_exact_float(serialization_audit.get("fp16_max"), float(torch.finfo(torch.float16).max))
            or not _is_exact_bool(serialization_audit.get("upstream_repair_required"), False)
        ):
            raise ValueError(f"Stage C {expected_lane} checkpoint serialization audit {epoch} drift")
        for state_name in ("model", "ema", "optimizer"):
            state_audit = serialization_audit.get(state_name)
            required_keys = {
                "floating_tensor_count",
                "element_count",
                "max_abs",
                "finite",
                "fp16_representable",
            }
            if state_name == "optimizer":
                required_keys.add("fp16_converted_tensor_count")
            if (
                not isinstance(state_audit, Mapping)
                or set(state_audit) != required_keys
                or type(state_audit.get("floating_tensor_count")) is not int
                or state_audit.get("floating_tensor_count") <= 0
                or type(state_audit.get("element_count")) is not int
                or state_audit.get("element_count") <= 0
                or not _is_finite_json_number(state_audit.get("max_abs"))
                or state_audit.get("max_abs") < 0.0
                or state_audit.get("max_abs") > float(torch.finfo(torch.float16).max)
                or not _is_exact_bool(state_audit.get("finite"), True)
                or not _is_exact_bool(state_audit.get("fp16_representable"), True)
                or (
                    state_name == "optimizer"
                    and type(state_audit.get("fp16_converted_tensor_count")) is not int
                )
                or (
                    state_name == "optimizer"
                    and state_audit.get("fp16_converted_tensor_count") <= 0
                )
            ):
                raise ValueError(f"Stage C {expected_lane} {state_name} serialization audit {epoch} drift")
        if (
            not _is_exact_int(record.get("epoch_zero_based"), epoch)
            or not _is_exact_int(record.get("optimizer_updates"), expected_epoch_updates)
            or not _is_exact_int(record.get("ema_updates"), expected_epoch_updates)
            or not _strict_json_equal(record.get("path"), checkpoint_path)
            or not _strict_json_equal(record.get("sha256"), checkpoint_sha)
        ):
            raise ValueError(f"Stage C {expected_lane} trainer epoch record {epoch} drift")
        if (
            not _is_exact_int(row.get("epoch"), epoch)
            or not _is_exact_int(row.get("optimizer_updates"), expected_epoch_updates)
            or not _strict_json_equal(row.get("checkpoint"), checkpoint_path)
            or not _strict_json_equal(row.get("checkpoint_sha256"), checkpoint_sha)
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
                not _is_exact_int(scene_report.get("image_count"), expected_count)
                or not _is_exact_int(scene_report.get("true_head_total_count"), expected_count * 88 * 160)
                or not all(_is_finite_json_number(value) for value in scene_metrics)
            ):
                raise ValueError(f"Stage C {expected_lane} curve scene drift: epoch={epoch} scene={scene}")

    required_loss_columns = [f"train/{name}" for name in _loss_definition(expected_lane)["loss_names"]]
    loss_history = manifest.get("loss_history", {})
    loss_columns = loss_history.get("columns")
    loss_summaries = loss_history.get("loss_summaries")
    if (
        not isinstance(loss_history.get("path"), str)
        or not _is_sha256(loss_history.get("sha256"))
        or not _is_exact_int(loss_history.get("row_count"), epochs)
        or not isinstance(loss_columns, list)
        or not {"epoch", "time", *required_loss_columns}.issubset(loss_columns)
        or not _strict_json_equal(loss_history.get("required_loss_columns"), required_loss_columns)
        or not isinstance(loss_summaries, Mapping)
        or set(loss_summaries) != set(required_loss_columns)
    ):
        raise ValueError(f"Stage C {expected_lane} loss history drift")
    expected_custom = set(required_loss_columns) & {"train/dmetric_loss", "train/drange_loss"}
    if set(loss_columns) & {"train/dmetric_loss", "train/drange_loss"} != expected_custom:
        raise ValueError(f"Stage C {expected_lane} custom loss history drift")
    for column, summary in loss_summaries.items():
        if not isinstance(summary, Mapping) or set(summary) != {"first", "last", "min", "max"}:
            raise ValueError(f"Stage C {expected_lane} {column} loss summary drift")
        if not all(_is_finite_json_number(value) for value in summary.values()):
            raise ValueError(f"Stage C {expected_lane} {column} loss summary is non-finite")
    artifacts = manifest.get("artifacts", {})
    if not _strict_json_equal(artifacts.get("results_csv_sha256"), loss_history.get("sha256")):
        raise ValueError(f"Stage C {expected_lane} results.csv artifact binding drift")

    portability = manifest.get("checkpoint_portability", {})
    final_checkpoint = checkpoints[-1]
    expected_portability = {
        "loaded": True,
        "criterion_none": True,
        "dynamic_forward_none": True,
        "head_count": 1,
        "repository_importable": False,
        "site_pth_processed": False,
        "path": final_checkpoint.get("path"),
        "sha256": final_checkpoint.get("sha256"),
    }
    if not _strict_json_equal(portability, expected_portability):
        raise ValueError(f"Stage C {expected_lane} clean checkpoint portability drift")

    expected_gate = evaluate_five_epoch_gate(rows) if epochs == 5 else evaluate_twenty_epoch_gate(rows)
    gate_key = "gate5" if epochs == 5 else "gate20_eligibility"
    gate_artifact_sha_key = f"{gate_key}_json_sha256"
    if not _strict_json_equal(manifest.get(gate_key), expected_gate):
        raise ValueError(f"Stage C {expected_lane} embedded {gate_key} drift")
    if not _strict_json_equal(artifacts.get(gate_artifact_sha_key), _json_payload_sha256(expected_gate)):
        raise ValueError(f"Stage C {expected_lane} {gate_key} artifact binding drift")

    return {
        "five_epoch_prerequisite": verified_prerequisite,
        "reference_prerequisite": verified_reference_prerequisite,
        "reference_only": reference_only,
        "direct_20_authorization": direct_20_authorization,
        "diagnostic_five_epoch_prerequisite": verified_diagnostic_prerequisite,
        "predecessor_decision": verified_predecessor,
        "diagnostic_only": expected_diagnostic_only,
    }


def _validate_twenty_epoch_manifest(
    manifest: Mapping[str, Any],
    curve: Mapping[str, Any],
    expected_lane: str,
    trusted_source_identity: Mapping[str, Any],
) -> dict[str, Any]:
    return _validate_run_manifest(manifest, curve, expected_lane, trusted_source_identity, 20)


def compare_twenty_epoch_lanes(
    control_manifest: Mapping[str, Any],
    control_curve: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    candidate_curve: Mapping[str, Any],
    *,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Apply the frozen matched 20-epoch clamp-gradient decision rule.

    Revision 7 also permits a C1 reference-only extension.  The numerical
    gate is unchanged; only the launch lineage differs.
    """
    candidate_lineage: dict[str, Any] | None = None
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
        if (
            not _strict_json_equal(curve.get("lane"), expected_lane)
            or not _is_exact_int(curve.get("epochs"), 20)
        ):
            raise ValueError(f"Stage C {label} curve lane/epoch drift")
        lineage = _validate_run_manifest(
            manifest,
            curve,
            expected_lane,
            trusted_source_identity,
            20,
            _decision_stack=_decision_stack,
        )
        if label == "candidate":
            candidate_lineage = lineage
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
        "candidate_eligibility_passed": bool(candidate_gate["eligibility_passed"]),
        "aggregate_epe_strictly_improves": float(candidate_final["epe_m"]) < float(control_final["epe_m"]),
        "true_head_saturation_reduction_ge_90pct": saturation_passed,
        "both_scene_epe_strictly_improve": all(
            report["epe_strictly_improved"] for report in scene_comparisons.values()
        ),
        "no_scene_rmse_regression_gt_10pct": all(
            report["rmse_regression_le_10pct"] for report in scene_comparisons.values()
        ),
    }
    passed = all(checks.values())
    candidate_eligible = bool(candidate_gate["eligibility_passed"])
    reference_only = bool((candidate_lineage or {}).get("reference_only", False))
    if passed:
        selected_candidate = "clamp-ste"
        next_lane = None
        stop_reason = None
        next_epochs = None
        transition_kind = "select"
    else:
        selected_candidate = None
        next_lane = "metric-loss"
        stop_reason = None
        next_epochs = 5
        transition_kind = "next-lane"
    return {
        "schema_version": 1,
        "protocol": "matched final-epoch19 raw/native/identity comparison",
        "epochs": 20,
        "control_lane": "control",
        "candidate_lane": "clamp-ste",
        "passed": passed,
        "reference_only": reference_only,
        "reference_extension_authorized": False,
        "candidate_absolute_eligibility": candidate_eligible,
        "absolute_eligibility": {
            "control": {
                "passed": bool(control_gate["eligibility_passed"]),
                "checks": dict(control_gate.get("checks", {})),
            },
            "candidate": {
                "passed": candidate_eligible,
                "checks": dict(candidate_gate.get("checks", {})),
            },
        },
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
        "reference_eligibility": {
            "control": bool(control_gate["eligibility_passed"]),
            "candidate": candidate_eligible,
        },
        "per_scene": scene_comparisons,
        "selected_candidate": selected_candidate,
        "next_lane": next_lane,
        "next_epochs": next_epochs,
        "transition_kind": transition_kind,
        "stop_reason": stop_reason,
        "five_epoch_prerequisite": (candidate_lineage or {}).get("five_epoch_prerequisite"),
        "reference_prerequisite": (candidate_lineage or {}).get("reference_prerequisite"),
        "predecessor_decision": (candidate_lineage or {}).get("predecessor_decision"),
        "diagnostic_only": bool((candidate_lineage or {}).get("diagnostic_only", False)),
        "matched_fingerprint": control_fingerprint,
    }


STAGE_C_PREDECESSOR = {
    "clamp-ste": "control",
    "metric-loss": "clamp-ste",
    "range-penalty": "metric-loss",
}


def _validated_comparison_run(
    label: str,
    manifest: Mapping[str, Any],
    curve: Mapping[str, Any],
    lane: str,
    epochs: int,
    trusted_source_identity: Mapping[str, Any],
    *,
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    expected_phase = "five-epoch-early-gate" if epochs == 5 else "twenty-epoch-extension"
    if manifest.get("status") != "completed" or manifest.get("lane") != lane:
        raise ValueError(f"Stage C {label} manifest status/lane drift")
    if manifest.get("phase") != expected_phase:
        raise ValueError(f"Stage C {label} manifest phase drift")
    if (
        not _strict_json_equal(curve.get("protocol"), "Stage A raw/native/identity")
        or not _strict_json_equal(curve.get("lane"), lane)
        or not _is_exact_int(curve.get("epochs"), epochs)
    ):
        raise ValueError(f"Stage C {label} curve protocol/lane/epoch drift")
    lineage = _validate_run_manifest(
        manifest,
        curve,
        lane,
        trusted_source_identity,
        epochs,
        _decision_stack=_decision_stack,
    )
    expected_curve_sha = manifest.get("artifacts", {}).get("raw_metric_curve_json_sha256")
    actual_curve_sha = _json_payload_sha256(curve)
    if expected_curve_sha != actual_curve_sha:
        raise ValueError(
            f"Stage C {label} curve hash mismatch: expected={expected_curve_sha}, actual={actual_curve_sha}"
        )
    gate = evaluate_five_epoch_gate(curve.get("rows", [])) if epochs == 5 else evaluate_twenty_epoch_gate(
        curve.get("rows", [])
    )
    return {
        "gate": gate,
        "final": gate["final"],
        "fingerprint": _matched_manifest_fingerprint(manifest),
        "lineage": lineage,
    }


def _saturation_comparison(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    minimum_reduction: float | None,
    require_strict_reduction: bool,
) -> dict[str, Any]:
    reference_total = int(reference["true_head_total_count"])
    candidate_total = int(candidate["true_head_total_count"])
    if reference_total <= 0 or candidate_total != reference_total:
        raise ValueError(
            f"Stage C saturation denominator mismatch: reference={reference_total}, candidate={candidate_total}"
        )
    reference_count = int(reference["true_head_ge_5_count"])
    candidate_count = int(candidate["true_head_ge_5_count"])
    if min(reference_count, candidate_count) < 0 or max(reference_count, candidate_count) > reference_total:
        raise ValueError("Stage C saturation counts are outside [0, true_head_total_count]")
    if reference_count == 0:
        reduction = None
        passed = candidate_count == 0
        mode = "both_zero" if candidate_count == 0 else "reference_zero_candidate_nonzero"
    else:
        reduction = 1.0 - candidate_count / reference_count
        if minimum_reduction is not None:
            passed = reduction >= minimum_reduction
        elif require_strict_reduction:
            passed = candidate_count < reference_count
        else:
            passed = True
        mode = "ratio"
    return {
        "denominator": reference_total,
        "reference_ge_5_count": reference_count,
        "candidate_ge_5_count": candidate_count,
        "reduction": reduction,
        "comparison_mode": mode,
        "passed": passed,
    }


def _scene_comparisons(
    reference: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    reference_scenes = reference.get("per_scene", {})
    candidate_scenes = candidate.get("per_scene", {})
    if set(reference_scenes) != set(SOURCE_SCENE_COUNTS["val"]) or set(candidate_scenes) != set(reference_scenes):
        raise ValueError("Stage C matched comparison scene set drift")
    reports = {}
    for scene, expected_count in SOURCE_SCENE_COUNTS["val"].items():
        reference_scene = reference_scenes[scene]
        candidate_scene = candidate_scenes[scene]
        if (
            int(reference_scene["image_count"]) != expected_count
            or int(candidate_scene["image_count"]) != expected_count
        ):
            raise ValueError(f"Stage C matched comparison scene count drift: {scene}")
        reference_epe = float(reference_scene["epe_m"])
        candidate_epe = float(candidate_scene["epe_m"])
        reference_rmse = float(reference_scene["rmse_m"])
        candidate_rmse = float(candidate_scene["rmse_m"])
        values = (reference_epe, candidate_epe, reference_rmse, candidate_rmse)
        if min(values) < 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Stage C matched comparison has invalid scene metrics: {scene}")
        reports[scene] = {
            "image_count": expected_count,
            "reference_epe_m": reference_epe,
            "candidate_epe_m": candidate_epe,
            "epe_strictly_improved": candidate_epe < reference_epe,
            "epe_nonworse": candidate_epe <= reference_epe,
            "reference_rmse_m": reference_rmse,
            "candidate_rmse_m": candidate_rmse,
            "rmse_ratio": candidate_rmse / reference_rmse if reference_rmse > 0 else None,
            "rmse_regression_le_10pct": candidate_rmse
            <= reference_rmse * (1.0 + TWENTY_EPOCH_SCENE_RMSE_REGRESSION_MAX),
        }
    return reports


def compare_cumulative_candidate_lanes(
    predecessor_manifest: Mapping[str, Any],
    predecessor_curve: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    candidate_curve: Mapping[str, Any],
    *,
    candidate_lane: str,
    epochs: int,
    trusted_source_identity: Mapping[str, Any],
    control_manifest: Mapping[str, Any] | None = None,
    control_curve: Mapping[str, Any] | None = None,
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Compare C1/C2/C3 against its direct predecessor and, at 20 epochs, original control."""
    if candidate_lane not in STAGE_C_PREDECESSOR:
        raise ValueError(f"unsupported cumulative Stage C candidate: {candidate_lane}")
    if epochs not in STAGE_C_EPOCH_CHOICES:
        raise ValueError(f"unsupported Stage C comparison epoch count: {epochs}")
    predecessor_lane = STAGE_C_PREDECESSOR[candidate_lane]
    predecessor = _validated_comparison_run(
        "predecessor",
        predecessor_manifest,
        predecessor_curve,
        predecessor_lane,
        epochs,
        trusted_source_identity,
        _decision_stack=_decision_stack,
    )
    candidate = _validated_comparison_run(
        "candidate", candidate_manifest, candidate_curve, candidate_lane, epochs, trusted_source_identity
        , _decision_stack=_decision_stack,
    )
    cross_revision = predecessor["fingerprint"].get("source_code", {}).get("commit") != candidate[
        "fingerprint"
    ].get("source_code", {}).get("commit")
    if cross_revision:
        marker = candidate_manifest.get("direct_20_authorization")
        if candidate_lane != "metric-loss" or epochs != 20 or marker is None:
            raise ValueError("Stage C cross-revision comparator is allowed only for Revision-8 direct C2-20")
        if _matched_training_fingerprint(predecessor["fingerprint"]) != _matched_training_fingerprint(
            candidate["fingerprint"]
        ):
            raise ValueError("Stage C cross-revision predecessor/candidate training contract drift")
    elif predecessor["fingerprint"] != candidate["fingerprint"]:
        raise ValueError("Stage C predecessor/candidate manifests are not matched outside the declared lane")

    predecessor_final = predecessor["final"]
    candidate_final = candidate["final"]
    predecessor_scenes = _scene_comparisons(predecessor_final, candidate_final)
    predecessor_saturation = _saturation_comparison(
        predecessor_final,
        candidate_final,
        minimum_reduction=None,
        require_strict_reduction=True,
    )
    if epochs == 5:
        predecessor_eligible = bool(predecessor["gate"]["passed"])
        candidate_eligible = bool(candidate["gate"]["passed"])
    else:
        predecessor_eligible = bool(predecessor["gate"]["eligibility_passed"])
        candidate_eligible = bool(candidate["gate"]["eligibility_passed"])

    predecessor_epe = float(predecessor_final["epe_m"])
    candidate_epe = float(candidate_final["epe_m"])
    strict_epe_lane = candidate_lane in {"clamp-ste", "metric-loss"}
    aggregate_incremental_passed = (
        candidate_epe < predecessor_epe if strict_epe_lane else candidate_epe <= predecessor_epe
    )
    scene_epe_incremental_passed = (
        all(report["epe_strictly_improved"] for report in predecessor_scenes.values())
        if strict_epe_lane
        else True
    )
    scene_rmse_incremental_passed = all(
        report["rmse_regression_le_10pct"] for report in predecessor_scenes.values()
    )
    require_incremental_saturation = True
    incremental_checks = {
        "candidate_eligibility_passed": candidate_eligible,
        "aggregate_epe_incremental_rule_passed": aggregate_incremental_passed,
        "scene_epe_incremental_rule_passed": scene_epe_incremental_passed,
        "no_predecessor_scene_rmse_regression_gt_10pct": scene_rmse_incremental_passed,
        "predecessor_saturation_rule_passed": (
            predecessor_saturation["passed"] if require_incremental_saturation else True
        ),
    }

    control_report = None
    promotion_checks: dict[str, bool] = {}
    matched_fingerprint = candidate["fingerprint"]
    control_eligible = True
    if epochs == 20:
        if control_manifest is None or control_curve is None:
            raise ValueError("Stage C 20-epoch cumulative comparison requires original control")
        control = _validated_comparison_run(
            "control", control_manifest, control_curve, "control", epochs, trusted_source_identity,
            _decision_stack=_decision_stack,
        )
        control_eligible = bool(control["gate"]["eligibility_passed"])
        control_cross_revision = control["fingerprint"].get("source_code", {}).get("commit") != matched_fingerprint.get(
            "source_code", {}
        ).get("commit")
        if control_cross_revision:
            if _matched_training_fingerprint(control["fingerprint"]) != _matched_training_fingerprint(
                matched_fingerprint
            ):
                raise ValueError("Stage C original control training contract is not matched across revisions")
        elif control["fingerprint"] != matched_fingerprint:
            raise ValueError("Stage C original control is not matched to predecessor/candidate")
        control_scenes = _scene_comparisons(control["final"], candidate_final)
        control_saturation = _saturation_comparison(
            control["final"],
            candidate_final,
            minimum_reduction=TWENTY_EPOCH_SATURATION_REDUCTION_MIN,
            require_strict_reduction=False,
        )
        promotion_checks = {
            "control_saturation_reduction_ge_90pct": control_saturation["passed"],
            "both_control_scene_epe_strictly_improve": all(
                report["epe_strictly_improved"] for report in control_scenes.values()
            ),
            "no_control_scene_rmse_regression_gt_10pct": all(
                report["rmse_regression_le_10pct"] for report in control_scenes.values()
            ),
        }
        control_report = {
            "aggregate": {
                "control_epe_m": control["final"]["epe_m"],
                "candidate_epe_m": candidate_final["epe_m"],
                "control_rmse_m": control["final"]["rmse_m"],
                "candidate_rmse_m": candidate_final["rmse_m"],
            },
            "saturation": control_saturation,
            "per_scene": control_scenes,
        }

    checks = {**incremental_checks, **promotion_checks}
    passed = all(checks.values())
    candidate_lineage = candidate.get("lineage", {})
    diagnostic_only = bool(candidate_lineage.get("diagnostic_only", False))
    reference_only = bool(candidate_lineage.get("reference_only", False))
    if reference_only:
        raise ValueError("Stage C reference-only marker is valid only for clamp-ste 20-epoch runs")
    if candidate_lane == "range-penalty" and epochs == 5:
        expected_diagnostic_only = bool(
            candidate_lineage.get("predecessor_decision", {}).get("diagnostic_only") is True
        )
        if diagnostic_only != expected_diagnostic_only:
            raise ValueError("Stage C range-penalty diagnostic-only lineage drift")
    elif diagnostic_only:
        raise ValueError("Stage C diagnostic-only marker is only valid for range-penalty 5-epoch runs")
    # Revision 7 Option B: a failed C1-5 may continue only as a reference
    # extension when its own absolute 5-epoch eligibility gate passed.  This
    # transition is intentionally explicit so a stale ``next_lane`` value
    # cannot be mistaken for C2 authorization.
    reference_extension_authorized = bool(
        candidate_lane == "clamp-ste"
        and epochs == 5
        and not passed
        and candidate_eligible
    )
    # Revision 8 Option B deliberately runs C2-20 as the matched comparator
    # for a fresh C3-20.  Even when C2-20 satisfies its absolute and control
    # checks, it must not terminate Stage C before C3 has had the same-epoch
    # comparison opportunity.  Keep ``passed`` as the numeric gate result,
    # but make the transition explicit and non-selecting.
    if passed and epochs == 20 and candidate_lane == "metric-loss":
        selected_candidate = None
        next_lane = "range-penalty"
        next_five_epoch_lane = None
        stop_reason = None
        next_epochs = 20
        transition_kind = "matched-comparator"
    elif passed and epochs == 20:
        selected_candidate = candidate_lane
        next_lane = None
        next_five_epoch_lane = None
        stop_reason = None
        next_epochs = None
        transition_kind = "select"
    elif passed and not diagnostic_only:
        selected_candidate = None
        next_lane = candidate_lane
        next_five_epoch_lane = None
        stop_reason = None
        next_epochs = 20 if epochs == 5 else None
        transition_kind = "normal-extension" if epochs == 5 else "next-lane"
    elif reference_extension_authorized:
        selected_candidate = None
        next_lane = "clamp-ste"
        next_five_epoch_lane = None
        next_epochs = 20
        transition_kind = "reference-extension"
        stop_reason = None
    elif candidate_lane == "clamp-ste":
        selected_candidate = None
        next_lane = None
        next_five_epoch_lane = None
        next_epochs = None
        transition_kind = "stop"
        stop_reason = "clamp-ste 5-epoch result failed absolute eligibility; reference extension is closed"
    elif candidate_lane == "metric-loss":
        selected_candidate = None
        next_lane = "range-penalty"
        next_five_epoch_lane = "range-penalty"
        next_epochs = 5
        transition_kind = "next-lane"
        stop_reason = None
    else:
        selected_candidate = None
        next_lane = None
        next_five_epoch_lane = None
        next_epochs = None
        transition_kind = "stop"
        stop_reason = (
            "range-penalty 5-epoch result is diagnostic-only because metric-loss lacked an eligible 20-epoch "
            "predecessor"
            if diagnostic_only and passed
            else "range-penalty is the final Stage C head/loss lane and did not pass"
        )
    return {
        "schema_version": 1,
        "protocol": f"matched final-epoch{epochs - 1} raw/native/identity cumulative comparison",
        "epochs": epochs,
        "predecessor_lane": predecessor_lane,
        "candidate_lane": candidate_lane,
        "passed": passed,
        "checks": checks,
        "thresholds": {
            "five_epoch_absolute_baseline": BASELINE if epochs == 5 else None,
            "twenty_epoch_candidate_epe_max_m": TWENTY_EPOCH_EPE_MAX_M if epochs == 20 else None,
            "twenty_epoch_candidate_rmse_max_m": TWENTY_EPOCH_RMSE_MAX_M if epochs == 20 else None,
            "control_saturation_reduction_min": (
                TWENTY_EPOCH_SATURATION_REDUCTION_MIN if epochs == 20 else None
            ),
            "scene_rmse_regression_max": TWENTY_EPOCH_SCENE_RMSE_REGRESSION_MAX,
            "incremental_epe_rule": "strictly lower" if strict_epe_lane else "not higher",
            "incremental_scene_epe_rule": (
                "strictly lower in both scenes" if strict_epe_lane else "not required"
            ),
            "incremental_saturation_rule": "strictly lower, or both zero" if require_incremental_saturation else None,
        },
        "incremental": {
            "aggregate": {
                "predecessor_epe_m": predecessor_final["epe_m"],
                "candidate_epe_m": candidate_final["epe_m"],
                "predecessor_rmse_m": predecessor_final["rmse_m"],
                "candidate_rmse_m": candidate_final["rmse_m"],
            },
            "saturation": predecessor_saturation,
            "per_scene": predecessor_scenes,
        },
        "control_promotion": control_report,
        "reference_eligibility": {
            "predecessor": predecessor_eligible,
            "control": control_eligible if epochs == 20 else None,
            "candidate": candidate_eligible,
        },
        # These are copied only after _validate_run_manifest has recursively
        # recomputed the referenced decision files.  They are part of the
        # decision core so a later verifier can detect summary tampering.
        "five_epoch_prerequisite": candidate_lineage.get("five_epoch_prerequisite"),
        "reference_prerequisite": candidate_lineage.get("reference_prerequisite"),
        "predecessor_decision": candidate_lineage.get("predecessor_decision"),
        "selected_candidate": selected_candidate,
        "advance_to_20_epochs": passed and epochs == 5 and not diagnostic_only,
        "reference_extension_authorized": reference_extension_authorized,
        "candidate_absolute_eligibility": candidate_eligible,
        "absolute_eligibility": {
            "predecessor": {
                "passed": predecessor_eligible,
                "checks": dict(predecessor["gate"].get("checks", {})),
            },
            "candidate": {
                "passed": candidate_eligible,
                "checks": dict(candidate["gate"].get("checks", {})),
            },
        },
        "next_five_epoch_lane": next_five_epoch_lane,
        "next_lane": next_lane,
        "next_epochs": next_epochs,
        "transition_kind": transition_kind,
        # Keep historical Revision-7 decision schemas byte-stable: the
        # marker is emitted only for the new Revision-8 C2-20 comparator
        # transition, rather than adding a ``false`` field to every older
        # cumulative decision during recursive recomputation.
        **({"matched_comparator_only": True} if transition_kind == "matched-comparator" else {}),
        "stop_reason": stop_reason,
        "reference_only": False,
        "diagnostic_only": diagnostic_only,
        "matched_fingerprint": matched_fingerprint,
    }


def write_twenty_epoch_comparison(
    control_manifest_path: str | Path,
    control_curve_path: str | Path,
    candidate_manifest_path: str | Path,
    candidate_curve_path: str | Path,
    output_path: str | Path,
    *,
    five_epoch_decision_path: str | Path | None = None,
    reference_decision_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write one fresh, hashed matched C1-20 decision artifact.

    A normal candidate binds ``five_epoch_decision``; a reference-only
    candidate binds ``reference_decision``.  The two inputs are mutually
    exclusive and one is required, so the top-level decision cannot silently
    lose the launch-authority edge.
    """
    inputs = {
        "control_manifest": Path(control_manifest_path).resolve(strict=True),
        "control_curve": Path(control_curve_path).resolve(strict=True),
        "candidate_manifest": Path(candidate_manifest_path).resolve(strict=True),
        "candidate_curve": Path(candidate_curve_path).resolve(strict=True),
    }
    candidate_manifest_payload = json.loads(inputs["candidate_manifest"].read_text(encoding="utf-8"))
    reference_only = candidate_manifest_payload.get("reference_only")
    if not isinstance(reference_only, bool):
        raise ValueError("Stage C C1-20 candidate reference-only marker drift")
    if reference_only:
        if reference_decision_path is None:
            raise ValueError("Stage C reference-only C1-20 writer requires reference_decision_path")
        if five_epoch_decision_path is not None:
            raise ValueError("Stage C reference-only C1-20 writer forbids five_epoch_decision_path")
        inputs["reference_decision"] = Path(reference_decision_path).resolve(strict=True)
    else:
        if reference_decision_path is not None:
            raise ValueError("Stage C normal C1-20 writer forbids reference_decision_path")
        if five_epoch_decision_path is None:
            raise ValueError("Stage C normal C1-20 writer requires five_epoch_decision_path")
        inputs["five_epoch_decision"] = Path(five_epoch_decision_path).resolve(strict=True)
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
    if "five_epoch_decision" in inputs:
        verified_five = verify_five_epoch_prerequisite(
            inputs["five_epoch_decision"],
            candidate_lane="clamp-ste",
            trusted_source_identity=trusted_source_identity,
        )
        embedded_five = payloads["candidate_manifest"].get("five_epoch_prerequisite")
        if not _strict_json_equal(embedded_five, verified_five):
            raise ValueError("Stage C C1-20 candidate five-epoch prerequisite does not match bound decision")
    if "reference_decision" in inputs:
        verified_reference = verify_reference_prerequisite(
            inputs["reference_decision"],
            trusted_source_identity=trusted_source_identity,
        )
        embedded_reference = payloads["candidate_manifest"].get("reference_prerequisite")
        if not _strict_json_equal(embedded_reference, verified_reference):
            raise ValueError("Stage C C1-20 candidate reference prerequisite does not match bound decision")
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


def write_cumulative_candidate_comparison(
    predecessor_manifest_path: str | Path,
    predecessor_curve_path: str | Path,
    candidate_manifest_path: str | Path,
    candidate_curve_path: str | Path,
    output_path: str | Path,
    *,
    candidate_lane: str,
    epochs: int,
    control_manifest_path: str | Path | None = None,
    control_curve_path: str | Path | None = None,
    predecessor_decision_path: str | Path | None = None,
    five_epoch_decision_path: str | Path | None = None,
    diagnostic_five_epoch_decision_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write one fresh cumulative decision with explicit lineage inputs.

    The predecessor decision authorizes the lane transition, while the
    same-epoch predecessor manifest/curve remains the numerical comparator.
    A 20-epoch candidate must additionally bind its passed five-epoch decision.
    """
    inputs = {
        "predecessor_manifest": Path(predecessor_manifest_path).resolve(strict=True),
        "predecessor_curve": Path(predecessor_curve_path).resolve(strict=True),
        "candidate_manifest": Path(candidate_manifest_path).resolve(strict=True),
        "candidate_curve": Path(candidate_curve_path).resolve(strict=True),
    }
    candidate_manifest_payload = json.loads(inputs["candidate_manifest"].read_text(encoding="utf-8"))
    direct_20 = (
        epochs == 20
        and candidate_lane == "metric-loss"
        and candidate_manifest_payload.get("direct_20_authorization") is not None
    )
    diagnostic_extension = (
        epochs == 20
        and candidate_lane == "range-penalty"
        and candidate_manifest_payload.get("diagnostic_five_epoch_prerequisite") is not None
    )
    if epochs == 20:
        if control_manifest_path is None or control_curve_path is None:
            raise ValueError("Stage C 20-epoch cumulative writer requires original control paths")
        inputs["control_manifest"] = Path(control_manifest_path).resolve(strict=True)
        inputs["control_curve"] = Path(control_curve_path).resolve(strict=True)
        if direct_20:
            if five_epoch_decision_path is not None:
                raise ValueError("Stage C direct metric-loss 20-epoch writer forbids five_epoch_decision_path")
            if diagnostic_five_epoch_decision_path is not None:
                raise ValueError("Stage C direct metric-loss 20-epoch writer forbids diagnostic prerequisite")
        elif diagnostic_extension:
            if five_epoch_decision_path is not None:
                raise ValueError("Stage C diagnostic C3-20 writer forbids normal five_epoch_decision_path")
            if diagnostic_five_epoch_decision_path is None:
                raise ValueError("Stage C diagnostic C3-20 writer requires diagnostic_five_epoch_decision_path")
            inputs["diagnostic_five_epoch_decision"] = Path(
                diagnostic_five_epoch_decision_path
            ).resolve(strict=True)
        else:
            if five_epoch_decision_path is None:
                raise ValueError("Stage C 20-epoch cumulative writer requires five_epoch_decision_path")
            inputs["five_epoch_decision"] = Path(five_epoch_decision_path).resolve(strict=True)
    elif control_manifest_path is not None or control_curve_path is not None:
        raise ValueError("Stage C 5-epoch cumulative writer forbids unused control paths")
    elif five_epoch_decision_path is not None:
        raise ValueError("Stage C 5-epoch cumulative writer forbids five_epoch_decision_path")
    elif diagnostic_five_epoch_decision_path is not None:
        raise ValueError("Stage C 5-epoch cumulative writer forbids diagnostic_five_epoch_decision_path")
    if candidate_lane in {"metric-loss", "range-penalty"}:
        if predecessor_decision_path is None:
            raise ValueError(f"Stage C {candidate_lane} writer requires predecessor_decision_path")
        inputs["predecessor_decision"] = Path(predecessor_decision_path).resolve(strict=True)
    elif predecessor_decision_path is not None:
        raise ValueError("Stage C clamp-ste writer forbids predecessor_decision_path")
    destination = Path(output_path).resolve()
    if destination.exists():
        raise FileExistsError(f"Stage C comparison output already exists: {destination}")
    payloads = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()}
    prefixes = ["predecessor", "candidate", *(("control",) if epochs == 20 else ())]
    for prefix in prefixes:
        expected_curve_sha = payloads[f"{prefix}_manifest"].get("artifacts", {}).get(
            "raw_metric_curve_json_sha256"
        )
        actual_curve_sha = sha256_file(inputs[f"{prefix}_curve"])
        if expected_curve_sha != actual_curve_sha:
            raise ValueError(
                f"Stage C {prefix} curve file SHA mismatch: expected={expected_curve_sha}, actual={actual_curve_sha}"
            )
    trusted_source_identity = source_code_identity(
        str(payloads["candidate_manifest"].get("source_code", {}).get("commit"))
    )
    trusted_source_identity = _augment_trusted_source_identity(
        trusted_source_identity,
        [payloads["predecessor_manifest"], *([payloads["control_manifest"]] if "control_manifest" in payloads else [])],
    )
    if "predecessor_decision" in inputs:
        verified_predecessor = verify_predecessor_decision(
            inputs["predecessor_decision"],
            current_lane=candidate_lane,
            current_epochs=epochs,
            trusted_source_identity=trusted_source_identity,
        )
        embedded = payloads["candidate_manifest"].get("predecessor_decision")
        if not _strict_json_equal(embedded, verified_predecessor):
            raise ValueError("Stage C candidate predecessor decision does not match bound decision file")
    if "five_epoch_decision" in inputs:
        verified_five = verify_five_epoch_prerequisite(
            inputs["five_epoch_decision"],
            candidate_lane=candidate_lane,
            trusted_source_identity=trusted_source_identity,
        )
        embedded = payloads["candidate_manifest"].get("five_epoch_prerequisite")
        if not _strict_json_equal(embedded, verified_five):
            raise ValueError("Stage C candidate five-epoch prerequisite does not match bound decision file")
    if "diagnostic_five_epoch_decision" in inputs:
        verified_diagnostic = verify_diagnostic_five_epoch_prerequisite(
            inputs["diagnostic_five_epoch_decision"],
            trusted_source_identity=trusted_source_identity,
        )
        embedded = payloads["candidate_manifest"].get("diagnostic_five_epoch_prerequisite")
        if not _strict_json_equal(embedded, verified_diagnostic):
            raise ValueError("Stage C candidate diagnostic prerequisite does not match bound decision file")
    elif direct_20:
        marker = payloads["candidate_manifest"].get("direct_20_authorization")
        predecessor_summary = payloads["candidate_manifest"].get("predecessor_decision", {})
        expected_marker = _direct_20_authorization(
            payloads["candidate_manifest"]["source_code"]["commit"],
            predecessor_summary.get("source_commit"),
        )
        if not _strict_json_equal(marker, expected_marker):
            raise ValueError("Stage C direct metric-loss 20-epoch authorization marker drift")
    report = compare_cumulative_candidate_lanes(
        payloads["predecessor_manifest"],
        payloads["predecessor_curve"],
        payloads["candidate_manifest"],
        payloads["candidate_curve"],
        candidate_lane=candidate_lane,
        epochs=epochs,
        trusted_source_identity=trusted_source_identity,
        control_manifest=payloads.get("control_manifest"),
        control_curve=payloads.get("control_curve"),
    )
    report["created_at"] = _utc_now()
    report["inputs"] = {
        name: {"path": str(path), "sha256": sha256_file(path)} for name, path in inputs.items()
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json(destination, report)
    return report


def _recompute_decision_file(
    decision_path: str | Path,
    *,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Reopen every bound input and reproduce a Stage-C decision byte-for-byte in memory."""
    path = Path(decision_path).resolve(strict=True)
    path_key = str(path)
    decision_stack = _decision_stack or frozenset()
    if path_key in decision_stack:
        raise ValueError(f"Stage C decision lineage cycle detected at {path}")
    active_stack = frozenset((*decision_stack, path_key))
    decision = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decision, Mapping):
        raise ValueError("Stage C decision must be a JSON object")
    candidate_lane = decision.get("candidate_lane")
    raw_epochs = decision.get("epochs")
    # Every decision, including the dedicated C1-20 comparator, must carry an
    # explicit integer epoch count.  Do not infer 20 from the lane: omission
    # is a schema/tamper error, not a backwards-compatible default.
    if isinstance(raw_epochs, bool) or not isinstance(raw_epochs, int):
        raise ValueError("Stage C decision epoch count is missing or not an integer")
    epochs = raw_epochs
    if candidate_lane not in STAGE_C_PREDECESSOR or epochs not in STAGE_C_EPOCH_CHOICES:
        raise ValueError("Stage C decision lane/epoch drift")
    input_records = decision.get("inputs")
    cumulative_inputs = {
        "predecessor_manifest",
        "predecessor_curve",
        "candidate_manifest",
        "candidate_curve",
        *(("control_manifest", "control_curve") if epochs == 20 else ()),
        *(("predecessor_decision",) if candidate_lane in {"metric-loss", "range-penalty"} else ()),
        *(("five_epoch_decision",) if epochs == 20 and candidate_lane != "clamp-ste" else ()),
    }
    input_names = set(input_records) if isinstance(input_records, Mapping) else set()
    # C1-20 uses the dedicated control/candidate comparator.  Revision 7
    # requires exactly one explicit launch-authority edge selected by the
    # candidate manifest marker: ``five_epoch_decision`` for normal mode or
    # ``reference_decision`` for reference-only mode.
    c1_twenty_base_inputs = {
        "control_manifest",
        "control_curve",
        "candidate_manifest",
        "candidate_curve",
    }
    is_c1_twenty = candidate_lane == "clamp-ste" and epochs == 20
    if is_c1_twenty:
        candidate_record = input_records.get("candidate_manifest") if isinstance(input_records, Mapping) else None
        candidate_path = candidate_record.get("path") if isinstance(candidate_record, Mapping) else None
        candidate_sha = candidate_record.get("sha256") if isinstance(candidate_record, Mapping) else None
        if (
            not isinstance(candidate_record, Mapping)
            or set(candidate_record) != {"path", "sha256"}
            or not isinstance(candidate_path, str)
            or not Path(candidate_path).is_absolute()
            or not _is_sha256(candidate_sha)
        ):
            raise ValueError("Stage C C1-20 candidate manifest input is missing")
        candidate_path_resolved = Path(candidate_path).resolve(strict=True)
        if sha256_file(candidate_path_resolved) != candidate_sha:
            raise ValueError("Stage C decision candidate_manifest SHA mismatch")
        candidate_payload = json.loads(candidate_path_resolved.read_text(encoding="utf-8"))
        reference_only = candidate_payload.get("reference_only")
        if not isinstance(reference_only, bool):
            raise ValueError("Stage C C1-20 candidate reference-only marker drift")
        authority_name = "reference_decision" if reference_only else "five_epoch_decision"
        required_inputs = c1_twenty_base_inputs | {authority_name}
    else:
        required_inputs = cumulative_inputs
        # Revision-8 Option B authorizes a fresh metric-loss C2-20 directly
        # from the failed C1-20 decision.  Its candidate manifest carries the
        # authenticated marker, so no passed C2-5 decision is required.
        if candidate_lane == "metric-loss" and epochs == 20:
            candidate_record = input_records.get("candidate_manifest") if isinstance(input_records, Mapping) else None
            candidate_path = candidate_record.get("path") if isinstance(candidate_record, Mapping) else None
            candidate_sha = candidate_record.get("sha256") if isinstance(candidate_record, Mapping) else None
            if not isinstance(candidate_path, str) or not _is_sha256(candidate_sha):
                raise ValueError("Stage C metric-loss 20 candidate manifest input is missing")
            candidate_path_resolved = Path(candidate_path).resolve(strict=True)
            if sha256_file(candidate_path_resolved) != candidate_sha:
                raise ValueError("Stage C decision candidate_manifest SHA mismatch")
            candidate_payload = json.loads(candidate_path_resolved.read_text(encoding="utf-8"))
            if candidate_payload.get("direct_20_authorization") is not None:
                required_inputs = required_inputs - {"five_epoch_decision"}
        if candidate_lane == "range-penalty" and epochs == 20:
            candidate_record = input_records.get("candidate_manifest") if isinstance(input_records, Mapping) else None
            candidate_path = candidate_record.get("path") if isinstance(candidate_record, Mapping) else None
            candidate_sha = candidate_record.get("sha256") if isinstance(candidate_record, Mapping) else None
            if not isinstance(candidate_path, str) or not _is_sha256(candidate_sha):
                raise ValueError("Stage C range-penalty 20 candidate manifest input is missing")
            candidate_path_resolved = Path(candidate_path).resolve(strict=True)
            if sha256_file(candidate_path_resolved) != candidate_sha:
                raise ValueError("Stage C decision candidate_manifest SHA mismatch")
            candidate_payload = json.loads(candidate_path_resolved.read_text(encoding="utf-8"))
            if candidate_payload.get("diagnostic_five_epoch_prerequisite") is not None:
                required_inputs = (required_inputs - {"five_epoch_decision"}) | {
                    "diagnostic_five_epoch_decision"
                }
    if not isinstance(input_records, Mapping) or input_names != required_inputs:
        raise ValueError("Stage C decision input set drift")
    payloads: dict[str, Any] = {}
    for name in sorted(required_inputs):
        record = input_records[name]
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            raise ValueError(f"Stage C decision {name} identity drift")
        recorded_path = record.get("path")
        recorded_sha = record.get("sha256")
        if (
            not isinstance(recorded_path, str)
            or not Path(recorded_path).is_absolute()
            or not _is_sha256(recorded_sha)
        ):
            raise ValueError(f"Stage C decision {name} identity drift")
        input_path = Path(recorded_path).resolve(strict=True)
        if sha256_file(input_path) != recorded_sha:
            raise ValueError(f"Stage C decision {name} SHA mismatch")
        payloads[name] = json.loads(input_path.read_text(encoding="utf-8"))
    trusted_source_identity = _augment_trusted_source_identity(
        trusted_source_identity,
        [payload for name, payload in payloads.items() if str(name).endswith("manifest")],
    )
    # Decision files are first-class inputs.  Recompute each one recursively
    # before consuming any summary copied into a run manifest.  This also
    # catches a tampered child or a cycle in the lineage graph.
    if "predecessor_decision" in input_records:
        predecessor_summary = verify_predecessor_decision(
            input_records["predecessor_decision"]["path"],
            current_lane=candidate_lane,
            current_epochs=epochs,
            trusted_source_identity=trusted_source_identity,
            _decision_stack=active_stack,
        )
        candidate_summary = payloads["candidate_manifest"].get("predecessor_decision")
        if not _strict_json_equal(candidate_summary, predecessor_summary):
            raise ValueError("Stage C decision predecessor summary does not match its bound decision")
    if "five_epoch_decision" in input_records:
        five_summary = verify_five_epoch_prerequisite(
            input_records["five_epoch_decision"]["path"],
            candidate_lane=candidate_lane,
            trusted_source_identity=trusted_source_identity,
            _decision_stack=active_stack,
        )
        candidate_summary = payloads["candidate_manifest"].get("five_epoch_prerequisite")
        if not _strict_json_equal(candidate_summary, five_summary):
            raise ValueError("Stage C decision five-epoch summary does not match its bound decision")
    elif (
        candidate_lane == "metric-loss"
        and epochs == 20
        and payloads["candidate_manifest"].get("direct_20_authorization") is not None
    ):
        marker = payloads["candidate_manifest"].get("direct_20_authorization")
        predecessor_summary = payloads["candidate_manifest"].get("predecessor_decision", {})
        expected_marker = _direct_20_authorization(
            payloads["candidate_manifest"]["source_code"]["commit"],
            predecessor_summary.get("source_commit"),
        )
        if not _strict_json_equal(marker, expected_marker):
            raise ValueError("Stage C direct metric-loss 20-epoch authorization marker drift")
    if "diagnostic_five_epoch_decision" in input_records:
        diagnostic_summary = verify_diagnostic_five_epoch_prerequisite(
            input_records["diagnostic_five_epoch_decision"]["path"],
            trusted_source_identity=trusted_source_identity,
            _decision_stack=active_stack,
        )
        candidate_summary = payloads["candidate_manifest"].get("diagnostic_five_epoch_prerequisite")
        if not _strict_json_equal(candidate_summary, diagnostic_summary):
            raise ValueError("Stage C decision diagnostic prerequisite does not match its bound decision")
    if "reference_decision" in input_records:
        reference_summary = verify_reference_prerequisite(
            input_records["reference_decision"]["path"],
            trusted_source_identity=trusted_source_identity,
            _decision_stack=active_stack,
        )
        candidate_summary = payloads["candidate_manifest"].get("reference_prerequisite")
        if not _strict_json_equal(candidate_summary, reference_summary):
            raise ValueError("Stage C decision reference prerequisite does not match its bound decision")
    if is_c1_twenty:
        recomputed = compare_twenty_epoch_lanes(
            payloads["control_manifest"],
            payloads["control_curve"],
            payloads["candidate_manifest"],
            payloads["candidate_curve"],
            trusted_source_identity=trusted_source_identity,
            _decision_stack=active_stack,
        )
    else:
        recomputed = compare_cumulative_candidate_lanes(
            payloads["predecessor_manifest"],
            payloads["predecessor_curve"],
            payloads["candidate_manifest"],
            payloads["candidate_curve"],
            candidate_lane=candidate_lane,
            epochs=epochs,
            trusted_source_identity=trusted_source_identity,
            control_manifest=payloads.get("control_manifest"),
            control_curve=payloads.get("control_curve"),
            _decision_stack=active_stack,
        )
    recorded_core = dict(decision)
    recorded_core.pop("created_at", None)
    recorded_core.pop("inputs", None)
    if not _strict_json_equal(recorded_core, recomputed):
        raise ValueError("Stage C decision does not match recomputed inputs")
    return path, recomputed


def verify_five_epoch_prerequisite(
    decision_path: str | Path,
    *,
    candidate_lane: str,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Recompute and bind the matched 5-epoch decision required before a candidate 20-epoch run."""
    if candidate_lane not in STAGE_C_PREDECESSOR:
        raise ValueError(f"Stage C 20-epoch prerequisite is unsupported for lane {candidate_lane}")
    decision_payload = json.loads(Path(decision_path).resolve(strict=True).read_text(encoding="utf-8"))
    trusted_source_identity = _augment_trusted_source_identity_for_decision(
        decision_payload, trusted_source_identity
    )
    path, recomputed = _recompute_decision_file(
        decision_path,
        trusted_source_identity=trusted_source_identity,
        _decision_stack=_decision_stack,
    )
    if (
        recomputed.get("epochs") != 5
        or recomputed.get("passed") is not True
        or recomputed.get("advance_to_20_epochs") is not True
        or recomputed.get("candidate_lane") != candidate_lane
        or recomputed.get("next_lane") != candidate_lane
        or recomputed.get("selected_candidate") is not None
    ):
        raise ValueError(f"Stage C {candidate_lane} did not earn a matched 5-to-20-epoch promotion")
    source_commit = recomputed.get("matched_fingerprint", {}).get("source_code", {}).get("commit")
    trusted_commits = {trusted_source_identity.get("commit")}
    legacy = trusted_source_identity.get("_legacy_source_identities", {})
    if isinstance(legacy, Mapping):
        trusted_commits.update(legacy)
    if source_commit not in trusted_commits:
        raise ValueError("Stage C 5-epoch prerequisite source commit drift")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "candidate_lane": candidate_lane,
        "predecessor_lane": STAGE_C_PREDECESSOR[candidate_lane],
        "source_commit": source_commit,
        "passed": True,
        "advance_to_20_epochs": True,
    }


def verify_reference_prerequisite(
    decision_path: str | Path,
    *,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Verify the failed-but-eligible C1-5 decision used for reference C1-20.

    This is intentionally separate from :func:`verify_five_epoch_prerequisite`:
    a reference extension is authorized by a *failed* short comparison, while
    a normal extension is authorized only by a passed comparison.  Returning
    a fixed summary schema makes the manifest binding auditable and prevents a
    hand-written transition from opening C1-20.
    """
    decision_payload = json.loads(Path(decision_path).resolve(strict=True).read_text(encoding="utf-8"))
    trusted_source_identity = _augment_trusted_source_identity_for_decision(
        decision_payload, trusted_source_identity
    )
    path, recomputed = _recompute_decision_file(
        decision_path,
        trusted_source_identity=trusted_source_identity,
        _decision_stack=_decision_stack,
    )
    absolute = recomputed.get("absolute_eligibility", {})
    candidate_absolute = recomputed.get("candidate_absolute_eligibility")
    if isinstance(absolute, Mapping):
        candidate_report = absolute.get("candidate")
        if isinstance(candidate_report, Mapping):
            candidate_absolute = candidate_report.get("passed", candidate_absolute)
        elif candidate_report is not None:
            candidate_absolute = candidate_report
    if (
        recomputed.get("epochs") != 5
        or recomputed.get("candidate_lane") != "clamp-ste"
        or recomputed.get("passed") is not False
        or recomputed.get("selected_candidate") is not None
        or recomputed.get("diagnostic_only") is not False
        or candidate_absolute is not True
        or recomputed.get("reference_extension_authorized") is not True
        or recomputed.get("next_lane") != "clamp-ste"
        or not _is_exact_int(recomputed.get("next_epochs"), 20)
        or recomputed.get("transition_kind") != "reference-extension"
    ):
        raise ValueError(
            "Stage C clamp-ste did not earn a failed-but-eligible 5-to-20 reference extension"
        )
    source_commit = recomputed.get("matched_fingerprint", {}).get("source_code", {}).get("commit")
    trusted_commits = {trusted_source_identity.get("commit")}
    legacy = trusted_source_identity.get("_legacy_source_identities", {})
    if isinstance(legacy, Mapping):
        trusted_commits.update(legacy)
    if source_commit not in trusted_commits:
        raise ValueError("Stage C reference prerequisite source commit drift")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "candidate_lane": "clamp-ste",
        "predecessor_lane": "control",
        "source_commit": source_commit,
        "passed": False,
        "selected_candidate": None,
        "reference_extension_authorized": True,
        "candidate_absolute_eligibility": True,
        "next_lane": "clamp-ste",
        "next_epochs": 20,
        "transition_kind": "reference-extension",
    }


def verify_diagnostic_five_epoch_prerequisite(
    decision_path: str | Path,
    *,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Bind the passed Revision-7 diagnostic C3-5 result to Revision-8 C3-20.

    The old checkpoint is never promoted.  This proof only establishes that
    the range term passed its five-epoch diagnostic before a fresh C3-20 run
    is compared against fresh C2-20 and the original control-20.
    """
    decision_payload = json.loads(Path(decision_path).resolve(strict=True).read_text(encoding="utf-8"))
    trusted_source_identity = _augment_trusted_source_identity_for_decision(
        decision_payload, trusted_source_identity
    )
    path, recomputed = _recompute_decision_file(
        decision_path,
        trusted_source_identity=trusted_source_identity,
        _decision_stack=_decision_stack,
    )
    if (
        recomputed.get("epochs") != 5
        or recomputed.get("candidate_lane") != "range-penalty"
        or recomputed.get("passed") is not True
        or recomputed.get("diagnostic_only") is not True
        or recomputed.get("selected_candidate") is not None
        or recomputed.get("advance_to_20_epochs") is not False
        or recomputed.get("next_lane") is not None
        or recomputed.get("transition_kind") != "stop"
        or recomputed.get("candidate_absolute_eligibility") is not True
    ):
        raise ValueError("Stage C range-penalty diagnostic result did not earn Revision-8 C3-20 launch authority")
    source_commit = recomputed.get("matched_fingerprint", {}).get("source_code", {}).get("commit")
    trusted_commits = {trusted_source_identity.get("commit")}
    legacy = trusted_source_identity.get("_legacy_source_identities", {})
    if isinstance(legacy, Mapping):
        trusted_commits.update(legacy)
    if source_commit not in trusted_commits:
        raise ValueError("Stage C diagnostic five-epoch prerequisite source commit drift")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "candidate_lane": "range-penalty",
        "predecessor_lane": "metric-loss",
        "source_commit": source_commit,
        "passed": True,
        "diagnostic_only": True,
        "selected_candidate": None,
        "advance_to_20_epochs": False,
        "revision_8_candidate_extension_authorized": True,
    }


def verify_predecessor_decision(
    decision_path: str | Path,
    *,
    current_lane: str,
    current_epochs: int,
    trusted_source_identity: Mapping[str, Any],
    _decision_stack: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Require the direct predecessor to have completed and failed before a later cumulative lane."""
    if current_lane not in {"metric-loss", "range-penalty"}:
        raise ValueError(f"Stage C predecessor decision is unsupported for lane {current_lane}")
    decision_payload = json.loads(Path(decision_path).resolve(strict=True).read_text(encoding="utf-8"))
    trusted_source_identity = _augment_trusted_source_identity_for_decision(
        decision_payload, trusted_source_identity
    )
    path, recomputed = _recompute_decision_file(
        decision_path,
        trusted_source_identity=trusted_source_identity,
        _decision_stack=_decision_stack,
    )
    predecessor_lane = STAGE_C_PREDECESSOR[current_lane]
    decision_epochs = int(recomputed.get("epochs", 20 if predecessor_lane == "clamp-ste" else -1))
    allowed_epochs = {20}
    if current_lane == "range-penalty" and current_epochs == 5:
        allowed_epochs.add(5)
    failed_predecessor = (
        recomputed.get("passed") is False
        and recomputed.get("selected_candidate") is None
        and recomputed.get("next_lane") == current_lane
    )
    matched_c2_comparator = (
        current_lane == "range-penalty"
        and current_epochs == 20
        and predecessor_lane == "metric-loss"
        and decision_epochs == 20
        and recomputed.get("passed") is True
        and recomputed.get("selected_candidate") is None
        and recomputed.get("next_lane") == current_lane
        and recomputed.get("transition_kind") == "matched-comparator"
        and recomputed.get("matched_comparator_only") is True
    )
    if (
        recomputed.get("candidate_lane") != predecessor_lane
        or decision_epochs not in allowed_epochs
        or not (failed_predecessor or matched_c2_comparator)
    ):
        raise ValueError(
            f"Stage C {current_lane} requires a failed direct-predecessor decision "
            "or the explicit passed C2-20 matched-comparator transition; "
            f"got lane={recomputed.get('candidate_lane')} epochs={decision_epochs} "
            f"passed={recomputed.get('passed')} selected={recomputed.get('selected_candidate')} "
            f"next={recomputed.get('next_lane')}"
        )
    source_commit = recomputed.get("matched_fingerprint", {}).get("source_code", {}).get("commit")
    trusted_commits = {trusted_source_identity.get("commit")}
    legacy = trusted_source_identity.get("_legacy_source_identities", {})
    if isinstance(legacy, Mapping):
        trusted_commits.update(legacy)
    if source_commit not in trusted_commits:
        raise ValueError("Stage C predecessor decision source commit drift")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "predecessor_lane": predecessor_lane,
        "decision_epochs": decision_epochs,
        "next_lane": current_lane,
        "source_commit": source_commit,
        "passed": False,
        "selected_candidate": None,
        "diagnostic_only": current_lane == "range-penalty" and decision_epochs == 5,
    }


def _load_verified_official_depth_model(
    model_path: Path,
    yolo_factory: Callable[[str], Any] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the frozen official checkpoint and verify the exact head used by Stage C."""
    resolved = model_path.resolve(strict=True)
    if sha256_file(resolved) != OFFICIAL_PT_SHA256:
        raise ValueError("Stage C official checkpoint SHA drift")
    if yolo_factory is None:
        from ultralytics import YOLO

        yolo_factory = YOLO
    model = yolo_factory(str(resolved))
    if getattr(model, "task", None) != "depth":
        raise ValueError(f"Stage C checkpoint task must be depth, got {getattr(model, 'task', None)!r}")
    calibration_reset = _reset_depth_calibration_for_training(model)
    from ultralytics.nn.modules.head import Depth

    heads = [module for module in model.model.modules() if isinstance(module, Depth)]
    if len(heads) != 1:
        raise RuntimeError(f"expected exactly one official Depth head, found {len(heads)}")
    equivalence = verify_forward_and_gradient_contract(heads[0])
    return model, calibration_reset, equivalence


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
    reference_only = False
    reference_prerequisite: dict[str, Any] | None = None
    direct_20_authorization: dict[str, Any] | None = None
    diagnostic_five_epoch_prerequisite: dict[str, Any] | None = None
    direct_predecessor_source_commit: str | None = None
    if config.direct_20_authorized:
        if config.lane != "metric-loss" or config.epochs != 20:
            raise ValueError("--direct-20-authorized is allowed only for metric-loss 20-epoch runs")
        if config.five_epoch_decision is not None or config.reference_decision is not None:
            raise ValueError("--direct-20-authorized cannot be combined with another 20-epoch authority")
        if config.predecessor_decision is None:
            raise ValueError("--direct-20-authorized requires --predecessor-decision")
        direct_predecessor_source_commit = _direct_20_predecessor_source_commit(config.predecessor_decision)
        direct_20_authorization = _direct_20_authorization(
            source_identity["commit"], direct_predecessor_source_commit
        )
    if config.diagnostic_five_epoch_decision is not None:
        if config.lane != "range-penalty" or config.epochs != 20:
            raise ValueError("--diagnostic-five-epoch-decision is allowed only for range-penalty 20-epoch runs")
        diagnostic_five_epoch_prerequisite = verify_diagnostic_five_epoch_prerequisite(
            config.diagnostic_five_epoch_decision,
            trusted_source_identity=source_identity,
        )
    if config.reference_decision is not None:
        if config.lane != "clamp-ste" or config.epochs != 20:
            raise ValueError("--reference-decision is allowed only for clamp-ste 20-epoch runs")
        if config.five_epoch_decision is not None:
            raise ValueError("--reference-decision cannot be combined with --five-epoch-decision")
        reference_prerequisite = verify_reference_prerequisite(
            config.reference_decision,
            trusted_source_identity=source_identity,
        )
        reference_only = True
        five_epoch_prerequisite = None
    elif config.epochs == 20 and config.lane != "control" and not config.direct_20_authorized and config.diagnostic_five_epoch_decision is None:
        if config.five_epoch_decision is None:
            raise ValueError(f"Stage C {config.lane} 20-epoch run requires --five-epoch-decision")
        five_epoch_prerequisite = verify_five_epoch_prerequisite(
            config.five_epoch_decision,
            candidate_lane=config.lane,
            trusted_source_identity=source_identity,
        )
    else:
        if config.five_epoch_decision is not None:
            raise ValueError("--five-epoch-decision is allowed only for non-control 20-epoch runs")
        five_epoch_prerequisite = None
    if config.lane in {"metric-loss", "range-penalty"}:
        if config.predecessor_decision is None:
            raise ValueError(f"Stage C {config.lane} requires --predecessor-decision")
        predecessor_trust = source_identity
        if config.direct_20_authorized:
            predecessor_trust = _augment_trusted_source_identity_for_decision(
                json.loads(config.predecessor_decision.resolve(strict=True).read_text(encoding="utf-8")),
                source_identity,
            )
        predecessor_decision = verify_predecessor_decision(
            config.predecessor_decision,
            current_lane=config.lane,
            current_epochs=config.epochs,
            trusted_source_identity=predecessor_trust,
        )
        if config.direct_20_authorized:
            if predecessor_decision.get("decision_epochs") != 20 or predecessor_decision.get("next_lane") != "metric-loss":
                raise ValueError("--direct-20-authorized requires a failed C1-20 predecessor")
    else:
        if config.predecessor_decision is not None:
            raise ValueError("--predecessor-decision is allowed only for metric-loss and range-penalty lanes")
        predecessor_decision = None
    environment = environment_reader()
    _validate_environment({"environment": environment}, config.lane)
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"missing official Stage C checkpoint: {model_path}")
    if sha256_file(model_path) != OFFICIAL_PT_SHA256:
        raise ValueError("Stage C official checkpoint SHA drift")
    if not data_path.is_file():
        raise FileNotFoundError(f"missing Stage C dataset YAML: {data_path}")
    source_audit = audit_frozen_front_source(data_path)
    overrides = training_overrides(config, source_audit)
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
        "environment": environment,
        "five_epoch_prerequisite": five_epoch_prerequisite,
        "reference_prerequisite": reference_prerequisite,
        "direct_20_authorization": direct_20_authorization,
        "diagnostic_five_epoch_prerequisite": diagnostic_five_epoch_prerequisite,
        "reference_only": reference_only,
        "predecessor_decision": predecessor_decision,
        "diagnostic_only": bool(predecessor_decision and predecessor_decision.get("diagnostic_only") is True),
        "source_audit": source_audit,
        "effective_overrides": overrides,
    }
    _write_json(manifest_path, manifest)
    try:
        manifest["loss_contract"] = verify_loss_contract(config.lane)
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
        model, calibration_reset, equivalence = _load_verified_official_depth_model(model_path, yolo_factory)
        snapshot_dir = destination / "snapshots"
        snapshot_dir.mkdir()
        step0 = _save_identity_step0(model, snapshot_dir / "step0000.pt")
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
            trainer_factory, public_overrides = _bind_stage_c_trainer(overrides)
            model.train(trainer=trainer_factory, **public_overrides)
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
        loss_history = _audit_results_csv(train_dir / "results.csv", config.lane, config.epochs)
        checkpoint_portability = _verify_clean_checkpoint_load(
            train_dir / "weights" / f"epoch{config.epochs - 1}.pt"
        )
        manifest["training_completed_at"] = _utc_now()
        manifest["trainer"] = {
            "epoch_zero_based": trainer.epoch,
            "pipeline_build_count": trainer._pipeline_build_count,
            "optimizer_updates": trainer.optimizer_update_count,
            "ema_updates": int(trainer.ema.updates),
            "epoch_records": trainer.epoch_records,
            "loader_audit": trainer.loader_audit,
            "criterion_audit": trainer.criterion_audit,
        }
        manifest["checkpoints"] = checkpoints
        manifest["loss_history"] = loss_history
        manifest["checkpoint_portability"] = checkpoint_portability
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
                    "results_csv": loss_history["path"],
                    "results_csv_sha256": loss_history["sha256"],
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
        description="Run one frozen native YOLO26-Depth Stage-C control, clamp-STE, metric-loss, or range lane."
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
    parser.add_argument(
        "--predecessor-decision",
        type=Path,
        help="Required recomputable failed predecessor decision for metric-loss and range-penalty lanes.",
    )
    parser.add_argument("--source-commit", required=True, help="Full immutable local Git commit for this source copy.")
    authority_group = parser.add_mutually_exclusive_group()
    authority_group.add_argument(
        "--five-epoch-decision",
        type=Path,
        help="Required recomputable matched 5-epoch decision for a non-control 20-epoch lane.",
    )
    authority_group.add_argument(
        "--reference-decision",
        type=Path,
        help="Failed-but-eligible C1-5 decision authorizing a reference-only C1-20 run.",
    )
    authority_group.add_argument(
        "--diagnostic-five-epoch-decision",
        type=Path,
        help="Passed diagnostic-only C3-5 decision authorizing a fresh Revision-8 C3-20 run.",
    )
    parser.add_argument(
        "--direct-20-authorized",
        action="store_true",
        help="Revision-8 Option-B direct C2-20 launch after a failed C1-20 predecessor.",
    )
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
            five_epoch_decision=args.five_epoch_decision,
            predecessor_decision=args.predecessor_decision,
            reference_decision=args.reference_decision,
            direct_20_authorized=args.direct_20_authorized,
            diagnostic_five_epoch_decision=args.diagnostic_five_epoch_decision,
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
