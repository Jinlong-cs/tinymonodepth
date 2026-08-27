from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported manifest schema: {manifest.get('schema_version')}")
    return manifest


def decode_depth(output: np.ndarray, manifest: dict) -> np.ndarray:
    array = np.asarray(output)
    expected = manifest["output"]["shape"]
    if list(array.shape) != list(expected):
        raise ValueError(f"output shape {list(array.shape)} does not match manifest {expected}")
    profile = manifest["profile"]
    if profile == "full":
        depth = array
    elif profile == "lowres":
        calibration = manifest["calibration"]
        lower, upper = (float(value) for value in calibration["log_clamp"])
        log_depth = np.clip(array, lower, upper)
        depth = np.exp(
            float(calibration["cal_a"]) * log_depth
            + float(calibration["cal_b"])
        )
        target_height, target_width = manifest["input"]["shape"][2:]
        import cv2

        depth = np.stack(
            [cv2.resize(sample[0], (target_width, target_height), interpolation=cv2.INTER_LINEAR) for sample in depth],
            axis=0,
        )[:, None]
    else:
        raise ValueError(f"unsupported profile: {profile}")
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("decoded depth contains non-finite or non-positive values")
    return depth.astype(np.float32, copy=False)
