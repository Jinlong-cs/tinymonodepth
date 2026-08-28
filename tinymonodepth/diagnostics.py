from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .checkpoint import inspect_checkpoint
from .evaluation import (
    DEPTH_BUCKETS,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    DepthPair,
    MetricAccumulator,
    _load_target,
    _safe_prediction,
    load_depth_pairs,
)
from .hashing import sha256_file

TRAIN_SUBSET_COUNT = 256
DIAGNOSTIC_SEED = 20260828
DEFAULT_QUANTILE_CAPACITY = 1_000_000
EXP_5_M = math.exp(5.0)
STAGE_A_DATA_YAML_SHA256 = "e57efef42c12b68bce6f30c8cdf20198607575f9bbd7c9f574993fcdf0bad6a8"
STAGE_A_SOURCE_COUNTS = {"train": 2903, "val": 768}


@dataclass(frozen=True)
class SurfaceSpec:
    """One frozen Stage-A input surface."""

    name: str
    request_hw: tuple[int, int]
    mode: str
    stride: int = 32

    def report(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["request_hw"] = list(self.request_hw)
        if self.name == "rect-letterbox":
            payload["expected_actual_hw_for_352x640_source"] = [448, 768]
        return payload


SURFACES = {
    "native": SurfaceSpec("native", (352, 640), "scale-fill"),
    "rect-letterbox": SurfaceSpec("rect-letterbox", (768, 768), "rect-letterbox"),
    "scale-fill": SurfaceSpec("scale-fill", (768, 768), "scale-fill"),
}


@dataclass(frozen=True)
class InputGeometry:
    original_hw: tuple[int, int]
    input_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    pad_tblr: tuple[int, int, int, int]

    def report(self) -> dict[str, list[int]]:
        return {
            "original_hw": list(self.original_hw),
            "input_hw": list(self.input_hw),
            "resized_hw": list(self.resized_hw),
            "pad_tblr": list(self.pad_tblr),
        }


@dataclass(frozen=True)
class DiagnosticPrediction:
    """A prediction restored to source geometry plus the true final-conv logits."""

    depth_m: np.ndarray
    restored_raw_logit: np.ndarray
    head_raw_logit: np.ndarray
    geometry: InputGeometry
    model_fused: bool = True


def resolve_surface(name: str) -> SurfaceSpec:
    try:
        return SURFACES[name]
    except KeyError as exc:
        raise ValueError(f"unknown diagnostic surface {name!r}; choose from {sorted(SURFACES)}") from exc


def prepare_surface_image(path: str | Path, surface: SurfaceSpec) -> tuple[np.ndarray, InputGeometry]:
    """Read BGR, apply the exact frozen surface, and return normalized RGB CHW."""
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to decode image: {path}")
    original_hw = (int(image.shape[0]), int(image.shape[1]))
    request_h, request_w = surface.request_hw
    if surface.name == "native" and original_hw != surface.request_hw:
        raise ValueError(
            "native surface is the fixed deployment geometry and refuses implicit resize: "
            f"expected {surface.request_hw}, got {original_hw} for {path}"
        )

    if surface.mode == "scale-fill":
        prepared = cv2.resize(image, (request_w, request_h), interpolation=cv2.INTER_LINEAR)
        geometry = InputGeometry(
            original_hw=original_hw,
            input_hw=(request_h, request_w),
            resized_hw=(request_h, request_w),
            pad_tblr=(0, 0, 0, 0),
        )
    elif surface.mode == "rect-letterbox":
        original_h, original_w = original_hw
        ratio = min(request_h / original_h, request_w / original_w)
        resized_w = round(original_w * ratio)
        resized_h = round(original_h * ratio)
        pad_w = int(np.mod(request_w - resized_w, surface.stride))
        pad_h = int(np.mod(request_h - resized_h, surface.stride))
        left, right = round(pad_w / 2 - 0.1), round(pad_w / 2 + 0.1)
        top, bottom = round(pad_h / 2 - 0.1), round(pad_h / 2 + 0.1)
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        prepared = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        geometry = InputGeometry(
            original_hw=original_hw,
            input_hw=(int(prepared.shape[0]), int(prepared.shape[1])),
            resized_hw=(resized_h, resized_w),
            pad_tblr=(top, bottom, left, right),
        )
    else:
        raise ValueError(f"unsupported surface mode: {surface.mode}")

    rgb = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw), geometry


def restore_field_to_original(field: Any, geometry: InputGeometry) -> np.ndarray:
    """Match depth predictor geometry: resize to input, remove pad, resize to source."""
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(field).detach().float().reshape(1, 1, *np.asarray(field).shape[-2:])
    tensor = functional.interpolate(tensor, geometry.input_hw, mode="bilinear", align_corners=False)
    top, bottom, left, right = geometry.pad_tblr
    input_h, input_w = geometry.input_hw
    y_end = input_h - bottom
    x_end = input_w - right
    if top >= y_end or left >= x_end:
        raise ValueError(f"invalid crop geometry: {geometry}")
    tensor = tensor[..., top:y_end, left:x_end]
    tensor = functional.interpolate(tensor, geometry.original_hw, mode="bilinear", align_corners=False)
    return tensor.squeeze().cpu().numpy().astype(np.float32, copy=False)


def _torch_device(value: str) -> Any:
    from ultralytics.utils.torch_utils import select_device

    return select_device(value, verbose=False)


def direct_tensor_predictor(
    checkpoint: Path,
    pairs: Sequence[DepthPair],
    surface: SurfaceSpec,
    calibration_mode: str,
    device: str,
    batch: int,
) -> Iterable[DiagnosticPrediction]:
    """Run the torch model directly and hook ``Depth.head[-1]`` before clamp.

    The normal Results API only exposes decoded depth. This path intentionally
    captures the final convolution output so ``raw <= -4`` and ``raw >= 5``
    are observations, not decoded-depth guesses.
    """
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import Depth

    if calibration_mode not in {"stored", "identity"}:
        raise ValueError("calibration_mode must be stored or identity")
    wrapper = YOLO(str(checkpoint))
    if wrapper.task != "depth":
        raise ValueError(f"checkpoint task must be depth, got {wrapper.task!r}: {checkpoint}")
    model = wrapper.model
    # Ultralytics' normal PyTorch predictor constructs AutoBackend(fuse=True).
    # Fuse here as well so this diagnostic path differs only by exposing the
    # final-conv tensor, not by Conv/BN execution structure.
    model.fuse(verbose=False)
    heads = [module for module in model.modules() if isinstance(module, Depth)]
    if len(heads) != 1:
        raise ValueError(f"expected exactly one Ultralytics Depth head, found {len(heads)}")
    head = heads[0]
    if not hasattr(head, "head") or len(head.head) == 0:
        raise ValueError("Depth head does not expose its final prediction stack")

    max_stride = int(torch.as_tensor(model.stride).max().item())
    if max_stride != surface.stride:
        raise ValueError(f"surface stride {surface.stride} does not match model max stride {max_stride}")
    torch_device = _torch_device(device)
    model = model.to(torch_device).float().eval()
    cal_a = head.cal_a.detach().to(torch_device).float() if calibration_mode == "stored" else torch.ones(1, device=torch_device)
    cal_b = head.cal_b.detach().to(torch_device).float() if calibration_mode == "stored" else torch.zeros(1, device=torch_device)
    captured: list[torch.Tensor] = []

    def capture_raw(_module: Any, _inputs: Any, output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Depth final conv produced {type(output).__name__}, expected Tensor")
        captured.append(output.detach())

    hook = head.head[-1].register_forward_hook(capture_raw)
    try:
        for start in range(0, len(pairs), batch):
            chunk = pairs[start : start + batch]
            prepared = [prepare_surface_image(pair.image, surface) for pair in chunk]
            shapes = {item[0].shape for item in prepared}
            if len(shapes) != 1:
                raise ValueError(
                    "one diagnostic batch produced mixed rect-letterbox shapes; use --batch 1 or homogeneous images"
                )
            inputs = torch.from_numpy(np.stack([item[0] for item in prepared])).to(torch_device)
            captured.clear()
            with torch.inference_mode():
                model(inputs)
            if len(captured) != 1:
                raise RuntimeError(f"expected one final-conv hook event per forward, got {len(captured)}")
            raw = captured[0].float()
            base_depth = raw.clamp(-4.0, 5.0).exp()
            decoded = base_depth.pow(cal_a) * cal_b.exp()
            for index, (_input, geometry) in enumerate(prepared):
                raw_head = raw[index, 0].cpu().numpy().astype(np.float32, copy=True)
                yield DiagnosticPrediction(
                    depth_m=restore_field_to_original(decoded[index, 0].cpu(), geometry),
                    restored_raw_logit=restore_field_to_original(raw[index, 0].cpu(), geometry),
                    head_raw_logit=raw_head,
                    geometry=geometry,
                    model_fused=True,
                )
    finally:
        hook.remove()


class DeterministicBoundedSample:
    """Uniform bounded sample using deterministic random priorities."""

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("quantile capacity must be positive")
        self.capacity = capacity
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._keys = np.empty(0, dtype=np.float64)
        self._values = np.empty(0, dtype=np.float32)
        self.seen = 0

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        keys = self._rng.random(values.size)
        self.seen += int(values.size)
        if self._values.size == self.capacity:
            # Retained keys are the globally smallest priorities. Candidates
            # above the current maximum cannot enter the reservoir, so discard
            # them before concatenation and avoid a full-capacity partition for
            # every image without changing the exact uniform sample.
            eligible = keys < float(self._keys.max())
            if not eligible.any():
                return
            keys, values = keys[eligible], values[eligible]
        if values.size > self.capacity:
            keep = np.argpartition(keys, self.capacity - 1)[: self.capacity]
            keys, values = keys[keep], values[keep]
        keys = np.concatenate((self._keys, keys))
        values = np.concatenate((self._values, values))
        if values.size > self.capacity:
            keep = np.argpartition(keys, self.capacity - 1)[: self.capacity]
            keys, values = keys[keep], values[keep]
        self._keys, self._values = keys, values

    def report(self) -> dict[str, Any]:
        quantiles = (0.01, 0.05, 0.5, 0.95, 0.99, 0.999)
        values = {
            f"p{quantile * 100:g}": float(np.quantile(self._values, quantile)) for quantile in quantiles
        } if self._values.size else {}
        return {
            "method": "uniform smallest random-priority reservoir",
            "seed": self.seed,
            "capacity": self.capacity,
            "seen_count": self.seen,
            "sample_count": int(self._values.size),
            "values_m": values,
        }


@dataclass
class ScaleOnlyLogStatistics:
    """Sufficient statistics for upstream's frozen a=1 log-scale calibration."""

    count: int = 0
    residual_sum: float = 0.0
    residual_squared_sum: float = 0.0

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        valid = np.isfinite(prediction) & (prediction > 0) & np.isfinite(target) & (target > 0)
        if not valid.any():
            return
        residual = np.log(target[valid]) - np.log(prediction[valid])
        self.count += int(residual.size)
        self.residual_sum += float(residual.sum())
        self.residual_squared_sum += float(np.square(residual).sum())

    def fit(self) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("cannot fit scale-only log calibration without finite positive pairs")
        b = self.residual_sum / self.count
        variance = max(self.residual_squared_sum / self.count - b * b, 0.0)
        return {
            "a": 1.0,
            "b": b,
            "multiplicative_scale": math.exp(b),
            "pair_count": self.count,
            "residual_std_log_m": math.sqrt(variance),
            "constraint": "upstream scale-only calibration: a is frozen to 1",
        }

    def report(self) -> dict[str, Any]:
        payload = {
            "pair_count": self.count,
            "sum_log_gt_minus_log_pred": self.residual_sum,
            "sum_squared_log_residual": self.residual_squared_sum,
        }
        if self.count:
            payload["fit"] = self.fit()
        else:
            payload["fit"] = None
        return payload


def fit_log_affine(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit the upstream-compatible log-affine form with slope frozen to a=1."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction and target shapes differ: {prediction.shape} versus {target.shape}")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != prediction.shape:
            raise ValueError(f"mask shape differs: {mask.shape} versus {prediction.shape}")
        prediction, target = prediction[mask], target[mask]
    statistics = ScaleOnlyLogStatistics()
    statistics.update(prediction, target)
    return statistics.fit()


def apply_log_affine(prediction: np.ndarray, *, a: float, b: float) -> np.ndarray:
    """Apply a diagnostic log calibration while enforcing the frozen scale-only slope."""
    if not math.isfinite(a) or not math.isclose(a, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"only upstream scale-only calibration is allowed; expected a=1, got {a}")
    if not math.isfinite(b):
        raise ValueError("log calibration b must be finite")
    prediction = np.asarray(prediction, dtype=np.float32)
    calibrated = prediction.copy()
    valid = np.isfinite(prediction) & (prediction > 0)
    calibrated[valid] = np.exp(np.log(prediction[valid].astype(np.float64)) + b).astype(np.float32)
    return calibrated


def load_diagnostic_log_affine_from(
    source_json: str | Path,
    *,
    checkpoint: str | Path,
    surface_name: str,
    calibration_mode: str,
) -> tuple[tuple[float, float], dict[str, Any]]:
    """Load a leak-free train256 scale fit and validate all transfer invariants."""
    source_path = Path(source_json).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"train diagnostics JSON does not exist: {source_path}")
    try:
        source = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid train diagnostics JSON {source_path}: {exc}") from exc
    if not isinstance(source, dict):
        raise ValueError(f"train diagnostics JSON root must be an object: {source_path}")

    checkpoint_path = Path(checkpoint).resolve()
    expected_sha = sha256_file(checkpoint_path)
    checks = {
        "source split": (source.get("dataset", {}).get("split"), "train"),
        "source image_count": (
            source.get("diagnostics", {}).get("raw_primary", {}).get("image_count"),
            TRAIN_SUBSET_COUNT,
        ),
        "checkpoint SHA": (source.get("checkpoint", {}).get("sha256"), expected_sha),
        "surface": (source.get("surface", {}).get("name"), surface_name),
        "calibration mode": (source.get("protocol", {}).get("calibration_mode"), calibration_mode),
    }
    mismatches = [f"{label}: got {actual!r}, expected {expected!r}" for label, (actual, expected) in checks.items() if actual != expected]
    subset = source.get("subset")
    if not isinstance(subset, dict):
        mismatches.append("source subset: missing deterministic train256 manifest")
    else:
        if subset.get("selected_count") != TRAIN_SUBSET_COUNT:
            mismatches.append(
                f"source subset selected_count: got {subset.get('selected_count')!r}, expected {TRAIN_SUBSET_COUNT}"
            )
        if subset.get("seed") != DIAGNOSTIC_SEED:
            mismatches.append(f"source subset seed: got {subset.get('seed')!r}, expected {DIAGNOSTIC_SEED}")
    if mismatches:
        raise ValueError("external calibration provenance mismatch: " + "; ".join(mismatches))

    fit = (
        source.get("diagnostics", {})
        .get("scale_only_log_calibration_fit", {})
        .get("fit")
    )
    if not isinstance(fit, dict) or "a" not in fit or "b" not in fit:
        raise ValueError("train diagnostics JSON has no completed scale-only log calibration fit")
    a, b = float(fit["a"]), float(fit["b"])
    apply_log_affine(np.ones(1, dtype=np.float32), a=a, b=b)
    source_scenes = sorted(source.get("per_scene", {}))
    if not source_scenes:
        raise ValueError("train diagnostics JSON has no per-scene evidence")
    provenance = {
        "type": "train256_diagnostics_json",
        "path": str(source_path),
        "sha256": sha256_file(source_path),
        "source_split": "train",
        "source_image_count": TRAIN_SUBSET_COUNT,
        "source_scenes": source_scenes,
        "source_dataset_yaml_sha256": source.get("dataset", {}).get("yaml_sha256"),
        "checkpoint_sha256": expected_sha,
        "surface": surface_name,
        "calibration_mode": calibration_mode,
    }
    return (a, b), provenance


@dataclass
class ErrorRegion:
    pixel_count: int = 0
    sae_m: float = 0.0
    sse_m2: float = 0.0

    def update(self, error: np.ndarray) -> None:
        error = np.asarray(error, dtype=np.float64)
        self.pixel_count += int(error.size)
        self.sae_m += float(np.abs(error).sum())
        self.sse_m2 += float(np.square(error).sum())

    def report(self, total_sae: float, total_sse: float) -> dict[str, Any]:
        return {
            "pixel_count": self.pixel_count,
            "epe_m": self.sae_m / self.pixel_count if self.pixel_count else None,
            "rmse_m": math.sqrt(self.sse_m2 / self.pixel_count) if self.pixel_count else None,
            "sae_m": self.sae_m,
            "sse_m2": self.sse_m2,
            "sae_contribution": self.sae_m / total_sae if total_sae else 0.0,
            "sse_contribution": self.sse_m2 / total_sse if total_sse else 0.0,
        }


@lru_cache(maxsize=8)
def border_ring_masks(height: int, width: int) -> dict[str, np.ndarray]:
    """Return disjoint pixel-center distance rings and the >=32 px interior."""
    yy, xx = np.indices((height, width), dtype=np.float32)
    distance = np.minimum.reduce((yy + 0.5, xx + 0.5, height - yy - 0.5, width - xx - 0.5))
    bounds = (0.0, 4.0, 8.0, 16.0, 32.0)
    masks = {
        f"{int(lower)}_to_{int(upper)}_px": (distance >= lower) & (distance < upper)
        for lower, upper in zip(bounds[:-1], bounds[1:])
    }
    masks["interior_ge_32_px"] = distance >= 32.0
    return masks


class DiagnosticAccumulator:
    def __init__(
        self,
        *,
        quantile_capacity: int,
        seed: int,
        applied_log_affine: tuple[float, float] | None,
    ):
        self.raw = MetricAccumulator()
        self.clipped = MetricAccumulator()
        self.median_aligned = MetricAccumulator()
        self.log_affine_applied = MetricAccumulator() if applied_log_affine is not None else None
        self.applied_log_affine = applied_log_affine
        self.prediction_sample = DeterministicBoundedSample(quantile_capacity, seed)
        self.raw_logit_sample = DeterministicBoundedSample(quantile_capacity, seed + 1)
        self.log_statistics = ScaleOnlyLogStatistics()
        self.depth_buckets_raw = {
            f"({lower:g},{upper:g}]m": MetricAccumulator() for lower, upper in DEPTH_BUCKETS
        }
        self.depth_buckets_external = (
            {f"({lower:g},{upper:g}]m": MetricAccumulator() for lower, upper in DEPTH_BUCKETS}
            if applied_log_affine is not None
            else None
        )
        self.rings = {name: ErrorRegion() for name in border_ring_masks(65, 65)}
        self.tail_denominator = 0
        self.tail_counts = {threshold: 0 for threshold in (8.0, 20.0, 100.0)}
        self.invalid_nonfinite = 0
        self.invalid_nonpositive = 0
        self.valid_target_count = 0
        self.raw_logit_valid_count = 0
        self.raw_logit_le_neg4 = 0
        self.raw_logit_ge_5 = 0
        self.head_count = 0
        self.head_finite_count = 0
        self.head_le_neg4 = 0
        self.head_ge_5 = 0
        self.head_exp5_proxy = 0
        self.median_scales: list[float] = []

    def update(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        restored_raw_logit: np.ndarray,
        head_raw_logit: np.ndarray,
    ) -> bool:
        prediction = np.asarray(prediction, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        restored_raw_logit = np.asarray(restored_raw_logit, dtype=np.float32)
        head_raw_logit = np.asarray(head_raw_logit, dtype=np.float32)
        if prediction.shape != target.shape or restored_raw_logit.shape != target.shape:
            raise ValueError(
                "diagnostic prediction, restored raw logit, and target must share source geometry: "
                f"{prediction.shape}, {restored_raw_logit.shape}, {target.shape}"
            )

        head_finite = np.isfinite(head_raw_logit)
        head_decoded = np.exp(np.clip(head_raw_logit, -4.0, 5.0))
        self.head_count += int(head_raw_logit.size)
        self.head_finite_count += int(head_finite.sum())
        self.head_le_neg4 += int((head_finite & (head_raw_logit <= -4.0)).sum())
        self.head_ge_5 += int((head_finite & (head_raw_logit >= 5.0)).sum())
        self.head_exp5_proxy += int((head_finite & np.isclose(head_decoded, EXP_5_M, rtol=1e-6)).sum())
        self.raw_logit_sample.update(head_raw_logit[head_finite])

        valid_target = np.isfinite(target) & (target > MIN_DEPTH_M) & (target <= MAX_DEPTH_M)
        if not valid_target.any():
            return False
        self.valid_target_count += int(valid_target.sum())
        finite_prediction = np.isfinite(prediction)
        positive_prediction = finite_prediction & (prediction > 0)
        self.invalid_nonfinite += int((valid_target & ~finite_prediction).sum())
        self.invalid_nonpositive += int((valid_target & finite_prediction & (prediction <= 0)).sum())

        safe, covered = _safe_prediction(prediction)
        self.raw.update(safe[valid_target], target[valid_target], covered[valid_target])
        clipped = np.clip(safe, MIN_DEPTH_M, MAX_DEPTH_M)
        self.clipped.update(clipped[valid_target], target[valid_target], covered[valid_target])

        fit_mask = valid_target & positive_prediction
        self.log_statistics.update(prediction[fit_mask], target[fit_mask])
        if fit_mask.any():
            median_scale = float(np.median(target[fit_mask]) / np.median(prediction[fit_mask]))
            self.median_scales.append(median_scale)
            median_prediction = prediction * median_scale
        else:
            median_prediction = prediction
        median_safe, median_covered = _safe_prediction(median_prediction)
        self.median_aligned.update(
            median_safe[valid_target], target[valid_target], median_covered[valid_target]
        )

        calibrated_safe = None
        calibrated_covered = None
        if self.log_affine_applied is not None and self.applied_log_affine is not None:
            calibrated = apply_log_affine(
                prediction, a=self.applied_log_affine[0], b=self.applied_log_affine[1]
            )
            calibrated_safe, calibrated_covered = _safe_prediction(calibrated)
            self.log_affine_applied.update(
                calibrated_safe[valid_target], target[valid_target], calibrated_covered[valid_target]
            )

        for lower, upper in DEPTH_BUCKETS:
            label = f"({lower:g},{upper:g}]m"
            bucket_mask = valid_target & (target > lower) & (target <= upper)
            self.depth_buckets_raw[label].update(
                safe[bucket_mask], target[bucket_mask], covered[bucket_mask]
            )
            if (
                self.depth_buckets_external is not None
                and calibrated_safe is not None
                and calibrated_covered is not None
            ):
                self.depth_buckets_external[label].update(
                    calibrated_safe[bucket_mask],
                    target[bucket_mask],
                    calibrated_covered[bucket_mask],
                )

        valid_prediction = prediction[fit_mask]
        self.tail_denominator += int(valid_prediction.size)
        for threshold in self.tail_counts:
            self.tail_counts[threshold] += int((valid_prediction > threshold).sum())
        self.prediction_sample.update(valid_prediction)

        raw_valid = valid_target & np.isfinite(restored_raw_logit)
        self.raw_logit_valid_count += int(raw_valid.sum())
        self.raw_logit_le_neg4 += int((raw_valid & (restored_raw_logit <= -4.0)).sum())
        self.raw_logit_ge_5 += int((raw_valid & (restored_raw_logit >= 5.0)).sum())

        error = safe - target
        for name, ring_mask in border_ring_masks(*target.shape).items():
            self.rings[name].update(error[valid_target & ring_mask])
        return True

    def report(self) -> dict[str, Any]:
        raw_report = self.raw.report()
        if raw_report["pixel_count"] == 0:
            return {
                "raw_primary": raw_report,
                "diagnostic_clip_0p2_8m": self.clipped.report(),
                "diagnostic_per_image_median_alignment": self.median_aligned.report(),
            }
        total_sae = self.raw.abs_error_sum
        total_sse = self.raw.squared_error_sum
        ring_reports = {
            name: region.report(total_sae, total_sse) for name, region in self.rings.items()
        }
        cumulative = {}
        ring_order = ("0_to_4_px", "4_to_8_px", "8_to_16_px", "16_to_32_px")
        for index, width in enumerate((4, 8, 16, 32), start=1):
            combined = ErrorRegion()
            for name in ring_order[:index]:
                region = self.rings[name]
                combined.pixel_count += region.pixel_count
                combined.sae_m += region.sae_m
                combined.sse_m2 += region.sse_m2
            cumulative[f"within_{width}_px"] = combined.report(total_sae, total_sse)
        median_scale_report = None
        if self.median_scales:
            median_scale_report = {
                "image_count": len(self.median_scales),
                "mean": float(np.mean(self.median_scales)),
                "min": float(np.min(self.median_scales)),
                "max": float(np.max(self.median_scales)),
            }
        report = {
            "raw_primary": raw_report,
            "diagnostic_clip_0p2_8m": self.clipped.report(),
            "diagnostic_per_image_median_alignment": {
                "metrics": self.median_aligned.report(),
                "scales": median_scale_report,
            },
            "prediction_distribution": {
                "domain": "finite positive predictions at valid GT pixels; invalids are excluded from tails",
                "valid_prediction_count": self.tail_denominator,
                "invalid_nonfinite_count": self.invalid_nonfinite,
                "invalid_nonpositive_count": self.invalid_nonpositive,
                "tail_counts": {f"gt_{threshold:g}m": count for threshold, count in self.tail_counts.items()},
                "tail_fractions": {
                    f"gt_{threshold:g}m": count / self.tail_denominator if self.tail_denominator else None
                    for threshold, count in self.tail_counts.items()
                },
                "quantiles": self.prediction_sample.report(),
            },
            "raw_logit_saturation": {
                "true_head_grid": {
                    "total_count": self.head_count,
                    "finite_count": self.head_finite_count,
                    "le_neg4_count": self.head_le_neg4,
                    "le_neg4_fraction": self.head_le_neg4 / self.head_finite_count if self.head_finite_count else None,
                    "ge_5_count": self.head_ge_5,
                    "ge_5_fraction": self.head_ge_5 / self.head_finite_count if self.head_finite_count else None,
                    "decoded_exp5_proxy_count": self.head_exp5_proxy,
                    "decoded_exp5_proxy_fraction": self.head_exp5_proxy / self.head_finite_count
                    if self.head_finite_count
                    else None,
                    "raw_logit_quantiles": self.raw_logit_sample.report(),
                },
                "restored_interpolated_at_valid_gt": {
                    "finite_count": self.raw_logit_valid_count,
                    "le_neg4_count": self.raw_logit_le_neg4,
                    "le_neg4_fraction": self.raw_logit_le_neg4 / self.raw_logit_valid_count
                    if self.raw_logit_valid_count
                    else None,
                    "ge_5_count": self.raw_logit_ge_5,
                    "ge_5_fraction": self.raw_logit_ge_5 / self.raw_logit_valid_count
                    if self.raw_logit_valid_count
                    else None,
                    "warning": "interpolation changes exact clamp-boundary occupancy; use true_head_grid for saturation",
                },
            },
            "border_error": {
                "distance_definition": "distance from pixel center to nearest image edge; half-open rings [lo, hi)",
                "disjoint": ring_reports,
                "cumulative": cumulative,
            },
            "depth_buckets": {
                label: {
                    "raw_primary": accumulator.report(),
                    "diagnostic_external_scale_only_calibration": (
                        self.depth_buckets_external[label].report()
                        if self.depth_buckets_external is not None
                        else None
                    ),
                }
                for label, accumulator in self.depth_buckets_raw.items()
            },
            "scale_only_log_calibration_fit": self.log_statistics.report(),
        }
        if self.log_affine_applied is not None and self.applied_log_affine is not None:
            report["diagnostic_external_scale_only_calibration"] = {
                "a": self.applied_log_affine[0],
                "b": self.applied_log_affine[1],
                "metrics": self.log_affine_applied.report(),
            }
        return report


def deterministic_stratified_subset(
    pairs: Sequence[DepthPair], count: int = TRAIN_SUBSET_COUNT, seed: int = DIAGNOSTIC_SEED
) -> tuple[list[DepthPair], dict[str, Any]]:
    """Select a proportional, deterministic subset using largest remainders by scene."""
    if count <= 0:
        raise ValueError("subset count must be positive")
    if not pairs:
        raise ValueError("cannot sample an empty pair list")
    groups: dict[str, list[DepthPair]] = defaultdict(list)
    for pair in pairs:
        groups[pair.scene].append(pair)
    for scene in groups:
        groups[scene].sort(key=lambda pair: str(pair.image))
    selected_count = min(count, len(pairs))
    quotas = {scene: selected_count * len(group) / len(pairs) for scene, group in groups.items()}
    allocations = {scene: min(len(groups[scene]), int(math.floor(quota))) for scene, quota in quotas.items()}
    remaining = selected_count - sum(allocations.values())
    order = sorted(groups, key=lambda scene: (-(quotas[scene] - math.floor(quotas[scene])), scene))
    while remaining:
        progressed = False
        for scene in order:
            if allocations[scene] < len(groups[scene]):
                allocations[scene] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("unable to allocate requested stratified subset")

    selected: list[DepthPair] = []
    for scene in sorted(groups):
        group = groups[scene]
        take = allocations[scene]
        scene_seed = seed ^ zlib.crc32(scene.encode("utf-8"))
        generator = np.random.default_rng(scene_seed)
        indices = np.sort(generator.choice(len(group), size=take, replace=False))
        selected.extend(group[int(index)] for index in indices)
    selected.sort(key=lambda pair: str(pair.image))
    digest = hashlib.sha256()
    entries = []
    for pair in selected:
        digest.update(f"{pair.scene}\0{pair.image}\0{pair.depth}\n".encode("utf-8"))
        entries.append({"scene": pair.scene, "image": str(pair.image), "depth": str(pair.depth)})
    manifest = {
        "schema_version": 1,
        "method": "proportional stratification by scene, largest remainder, deterministic per-scene sampling",
        "seed": seed,
        "requested_count": count,
        "source_count": len(pairs),
        "selected_count": len(selected),
        "source_scene_counts": {scene: len(groups[scene]) for scene in sorted(groups)},
        "selected_scene_counts": {scene: allocations[scene] for scene in sorted(groups)},
        "selection_sha256": digest.hexdigest(),
        "entries": entries,
    }
    return selected, manifest


Predictor = Callable[
    [Path, Sequence[DepthPair], SurfaceSpec, str, str, int], Iterable[DiagnosticPrediction]
]


def _geometry_key(geometry: InputGeometry) -> str:
    return json.dumps(geometry.report(), sort_keys=True, separators=(",", ":"))


def _summary_row(report: dict[str, Any]) -> dict[str, Any]:
    diagnostics = report["diagnostics"]
    raw = diagnostics["raw_primary"]["pixel_pooled"]
    clipped = diagnostics["diagnostic_clip_0p2_8m"]["pixel_pooled"]
    median = diagnostics["diagnostic_per_image_median_alignment"]["metrics"]["pixel_pooled"]
    tails = diagnostics["prediction_distribution"]["tail_fractions"]
    saturation = diagnostics["raw_logit_saturation"]["true_head_grid"]
    fit = diagnostics["scale_only_log_calibration_fit"]["fit"]
    row = {
        "checkpoint": report["checkpoint"]["path"],
        "checkpoint_sha256": report["checkpoint"]["sha256"],
        "split": report["dataset"]["split"],
        "surface": report["surface"]["name"],
        "calibration_mode": report["protocol"]["calibration_mode"],
        "image_count": diagnostics["raw_primary"]["image_count"],
        "pixel_count": diagnostics["raw_primary"]["pixel_count"],
        "raw_epe_m": raw["epe_m"],
        "raw_rmse_m": raw["rmse_m"],
        "raw_abs_rel": raw["abs_rel"],
        "raw_delta1": raw["delta1"],
        "clip_epe_m": clipped["epe_m"],
        "median_align_epe_m": median["epe_m"],
        "pred_gt_8m_fraction": tails["gt_8m"],
        "pred_gt_20m_fraction": tails["gt_20m"],
        "pred_gt_100m_fraction": tails["gt_100m"],
        "raw_le_neg4_fraction": saturation["le_neg4_fraction"],
        "raw_ge_5_fraction": saturation["ge_5_fraction"],
        "decoded_exp5_proxy_fraction": saturation["decoded_exp5_proxy_fraction"],
        "fit_a": fit["a"] if fit else None,
        "fit_b": fit["b"] if fit else None,
        "fit_scale": fit["multiplicative_scale"] if fit else None,
    }
    external = diagnostics.get("diagnostic_external_scale_only_calibration")
    row["external_scale_epe_m"] = external["metrics"]["pixel_pooled"]["epe_m"] if external else None
    return row


def run_diagnostics(
    checkpoint: str | Path,
    data_yaml: str | Path,
    output_dir: str | Path,
    *,
    split: str,
    surface_name: str,
    calibration_mode: str,
    device: str,
    batch: int,
    subset_count: int | None = None,
    subset_seed: int = DIAGNOSTIC_SEED,
    quantile_capacity: int = DEFAULT_QUANTILE_CAPACITY,
    diagnostic_log_affine: tuple[float, float] | None = None,
    diagnostic_log_affine_provenance: dict[str, Any] | None = None,
    expected_data_yaml_sha256: str | None = None,
    expected_source_count: int | None = None,
    predictor: Predictor = direct_tensor_predictor,
    checkpoint_reader: Callable[[Path], dict[str, Any]] = inspect_checkpoint,
) -> dict[str, Any]:
    if batch <= 0:
        raise ValueError("batch must be positive")
    if calibration_mode not in {"stored", "identity"}:
        raise ValueError("calibration_mode must be stored or identity")
    if diagnostic_log_affine is not None:
        apply_log_affine(np.ones(1, dtype=np.float32), a=diagnostic_log_affine[0], b=diagnostic_log_affine[1])
    elif diagnostic_log_affine_provenance is not None:
        raise ValueError("log-affine provenance was provided without calibration parameters")
    surface = resolve_surface(surface_name)
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"checkpoint must be an existing .pt file: {checkpoint_path}")
    pairs, dataset = load_depth_pairs(data_yaml, split)
    if expected_data_yaml_sha256 is not None and dataset.get("yaml_sha256") != expected_data_yaml_sha256:
        raise ValueError(
            "frozen Stage A dataset YAML mismatch: "
            f"got {dataset.get('yaml_sha256')!r}, expected {expected_data_yaml_sha256!r}"
        )
    if expected_source_count is not None and len(pairs) != expected_source_count:
        raise ValueError(
            f"frozen Stage A {split} count mismatch: got {len(pairs)}, expected {expected_source_count}"
        )
    if diagnostic_log_affine_provenance is not None:
        if split != "val":
            raise ValueError("a train256 calibration may only be transferred to --split val")
        source_scenes = set(diagnostic_log_affine_provenance.get("source_scenes", ()))
        target_scenes = {pair.scene for pair in pairs}
        overlap = sorted(source_scenes & target_scenes)
        if overlap:
            raise ValueError(f"external calibration leaks across train/val scene boundary: {overlap}")
        source_yaml_sha = diagnostic_log_affine_provenance.get("source_dataset_yaml_sha256")
        if source_yaml_sha != dataset.get("yaml_sha256"):
            raise ValueError(
                "external calibration dataset YAML mismatch: "
                f"source={source_yaml_sha!r} target={dataset.get('yaml_sha256')!r}"
            )

    destination = Path(output_dir).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    subset_manifest = None
    if subset_count is not None:
        pairs, subset_manifest = deterministic_stratified_subset(pairs, subset_count, subset_seed)
        manifest_path = destination / "subset_manifest.json"
        manifest_path.write_text(json.dumps(subset_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        dataset["subset_manifest"] = str(manifest_path)
        dataset["subset_manifest_sha256"] = sha256_file(manifest_path)
        dataset["source_image_count"] = dataset["image_count"]
        dataset["image_count"] = len(pairs)

    accumulator = DiagnosticAccumulator(
        quantile_capacity=quantile_capacity,
        seed=subset_seed,
        applied_log_affine=diagnostic_log_affine,
    )
    scenes: dict[str, DiagnosticAccumulator] = {}
    geometry_counts: dict[str, int] = defaultdict(int)
    fused_counts: dict[bool, int] = defaultdict(int)
    predictions = iter(predictor(checkpoint_path, pairs, surface, calibration_mode, device, batch))
    for pair in pairs:
        try:
            prediction = next(predictions)
        except StopIteration as exc:
            raise ValueError(f"predictor returned fewer than {len(pairs)} results") from exc
        if not isinstance(prediction, DiagnosticPrediction):
            raise TypeError(f"predictor must yield DiagnosticPrediction, got {type(prediction).__name__}")
        target = _load_target(pair)
        accumulator.update(
            prediction.depth_m,
            target,
            prediction.restored_raw_logit,
            prediction.head_raw_logit,
        )
        if pair.scene not in scenes:
            scene_seed = subset_seed ^ zlib.crc32(pair.scene.encode("utf-8"))
            scenes[pair.scene] = DiagnosticAccumulator(
                quantile_capacity=quantile_capacity,
                seed=scene_seed,
                applied_log_affine=diagnostic_log_affine,
            )
        scenes[pair.scene].update(
            prediction.depth_m,
            target,
            prediction.restored_raw_logit,
            prediction.head_raw_logit,
        )
        geometry_counts[_geometry_key(prediction.geometry)] += 1
        fused_counts[prediction.model_fused] += 1
    try:
        next(predictions)
    except StopIteration:
        pass
    else:
        raise ValueError(f"predictor returned more than {len(pairs)} results")

    diagnostics = accumulator.report()
    if diagnostics["raw_primary"]["pixel_count"] == 0:
        raise ValueError(f"no valid GT pixels in ({MIN_DEPTH_M:g}, {MAX_DEPTH_M:g}] m")
    if diagnostic_log_affine is not None:
        diagnostics["diagnostic_external_scale_only_calibration"]["provenance"] = (
            diagnostic_log_affine_provenance
            if diagnostic_log_affine_provenance is not None
            else {"type": "python_api_injected", "warning": "CLI transfer requires a validated train256 JSON"}
        )
    observed_geometries = [
        {"count": count, **json.loads(key)} for key, count in sorted(geometry_counts.items())
    ]
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint_reader(checkpoint_path),
        "dataset": dataset,
        "surface": {**surface.report(), "observed_geometries": observed_geometries},
        "protocol": {
            "primary": "raw metric depth; no alignment; no clipping of finite positive predictions",
            "valid_target": f"finite and >{MIN_DEPTH_M:g} m and <={MAX_DEPTH_M:g} m",
            "invalid_prediction": f"non-finite or non-positive values are penalized as {MAX_DEPTH_M:g} m",
            "calibration_mode": calibration_mode,
            "raw_logit_capture": "forward hook on the Ultralytics Depth.head[-1] final conv before clamp",
            "direct_torch_model_fused": {str(key).lower(): value for key, value in sorted(fused_counts.items())},
            "diagnostic_only": ["clip prediction to [0.2, 8] m", "per-image median alignment", "external scale-only log calibration"],
            "scale_calibration": "a=1 frozen; b=mean(log(gt)-log(pred)); fit only finite-positive pairs",
            "test_split_policy": "Stage A must not use the untouched front test split",
        },
        "diagnostics": diagnostics,
        "per_scene": {scene: scenes[scene].report() for scene in sorted(scenes)},
        "subset": subset_manifest,
    }
    json_path = destination / "diagnostics.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    row = _summary_row(report)
    csv_path = destination / "summary.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one auditable Stage-A YOLO26-Depth checkpoint/surface/split diagnosis."
    )
    parser.add_argument("checkpoint", type=Path, help="One official or epoch .pt checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="Front-only DiscoverMonoDepth YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory.")
    parser.add_argument("--split", choices=("train", "val"), required=True, help="Stage A never opens test.")
    parser.add_argument("--surface", choices=tuple(SURFACES), required=True)
    parser.add_argument("--calibration-mode", choices=("stored", "identity"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--train256",
        action="store_true",
        help=f"Use deterministic stratified {TRAIN_SUBSET_COUNT}-frame train subset, seed {DIAGNOSTIC_SEED}.",
    )
    parser.add_argument("--quantile-capacity", type=int, default=DEFAULT_QUANTILE_CAPACITY)
    parser.add_argument(
        "--diagnostic-log-affine-from",
        type=Path,
        help="Validated train256 diagnostics.json used for diagnostic-only scale transfer to val.",
    )
    return parser


def _stage_a_subset_contract(split: str, train256: bool) -> tuple[int | None, int]:
    """Enforce the frozen Stage A train256/full-val split contract for the CLI."""
    if split == "train":
        if not train256:
            raise ValueError("frozen Stage A train evaluation requires --train256")
        return TRAIN_SUBSET_COUNT, DIAGNOSTIC_SEED
    if split == "val":
        if train256:
            raise ValueError("--train256 is forbidden for frozen Stage A val768")
        return None, DIAGNOSTIC_SEED
    raise ValueError(f"unsupported frozen Stage A split: {split}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    subset_count, subset_seed = _stage_a_subset_contract(args.split, args.train256)
    diagnostic_log_affine = None
    diagnostic_log_affine_provenance = None
    if args.diagnostic_log_affine_from is not None:
        if args.split != "val":
            raise ValueError("--diagnostic-log-affine-from requires --split val")
        diagnostic_log_affine, diagnostic_log_affine_provenance = load_diagnostic_log_affine_from(
            args.diagnostic_log_affine_from,
            checkpoint=args.checkpoint,
            surface_name=args.surface,
            calibration_mode=args.calibration_mode,
        )
    report = run_diagnostics(
        args.checkpoint,
        args.data,
        args.output_dir,
        split=args.split,
        surface_name=args.surface,
        calibration_mode=args.calibration_mode,
        device=args.device,
        batch=args.batch,
        subset_count=subset_count,
        subset_seed=subset_seed,
        quantile_capacity=args.quantile_capacity,
        diagnostic_log_affine=diagnostic_log_affine,
        diagnostic_log_affine_provenance=diagnostic_log_affine_provenance,
        expected_data_yaml_sha256=STAGE_A_DATA_YAML_SHA256,
        expected_source_count=STAGE_A_SOURCE_COUNTS[args.split],
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
