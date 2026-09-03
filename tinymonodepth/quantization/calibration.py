from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..contracts import ImageShape
from ..hashing import sha256_file
from ..preprocess import read_rgb


def write_calibration_tensors(
    image_paths: list[Path],
    output_dir: str | Path,
    shape: ImageShape,
    preprocess: str = "identity",
    manifest_path: str | Path | None = None,
) -> tuple[list[Path], dict]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors: list[Path] = []
    sources = []
    for index, image_path in enumerate(image_paths):
        normalized = read_rgb(image_path, shape, mode=preprocess) * 255.0
        if normalized.shape != tuple(shape.as_nchw()[1:]) or not np.isfinite(normalized).all():
            raise ValueError(f"invalid calibration tensor for {image_path}: {normalized.shape}")
        tensor = np.expand_dims(normalized, axis=0).astype(np.float32, copy=False)
        tensor_path = output_dir / f"{index:06d}_{image_path.stem}.rgbchw"
        tensor.tofile(tensor_path)
        tensors.append(tensor_path)
        sources.append(
            {
                "source": str(image_path.resolve()),
                "source_sha256": sha256_file(image_path),
                "tensor": str(tensor_path),
                "tensor_sha256": sha256_file(tensor_path),
                "shape": list(tensor.shape),
                "dtype": "float32",
                "value_range": [0.0, 255.0],
            }
        )
    if not tensors:
        raise ValueError("no calibration tensors were written")
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_shape": shape.as_nchw(),
        "preprocess": preprocess,
        "normalization": "raw RGB float32 [0,255]; mapper applies data_scale=1/255",
        "count": len(tensors),
        "entries": sources,
    }
    manifest_path = Path(manifest_path).resolve() if manifest_path else output_dir.parent / "calibration_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest["manifest_path"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return tensors, manifest
