from __future__ import annotations

from pathlib import Path

import numpy as np

from .contracts import ImageShape

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no supported images found under {root}")
    return paths


def sample_paths(paths: list[Path], count: int, seed: int = 42) -> list[Path]:
    if count <= 0 or count >= len(paths):
        return list(paths)
    generator = np.random.default_rng(seed)
    indices = np.sort(generator.choice(len(paths), size=count, replace=False))
    return [paths[int(index)] for index in indices]


def read_rgb(path: str | Path, shape: ImageShape, mode: str = "identity") -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to decode image: {path}")
    target_height, target_width = shape.height, shape.width
    if mode == "identity":
        if image.shape[:2] != (target_height, target_width):
            raise ValueError(
                f"identity preprocessing requires {target_width}x{target_height}, got "
                f"{image.shape[1]}x{image.shape[0]} for {path}"
            )
        prepared = image
    elif mode == "resize":
        prepared = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    elif mode == "letterbox":
        scale = min(target_width / image.shape[1], target_height / image.shape[0])
        resized_width = round(image.shape[1] * scale)
        resized_height = round(image.shape[0] * scale)
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        prepared = np.full((target_height, target_width, 3), 114, dtype=np.uint8)
        left = (target_width - resized_width) // 2
        top = (target_height - resized_height) // 2
        prepared[top : top + resized_height, left : left + resized_width] = resized
    else:
        raise ValueError(f"unsupported preprocessing mode: {mode}")
    rgb = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0


def deterministic_batch(paths: list[Path] | None, shape: ImageShape, seed: int = 42) -> np.ndarray:
    if paths:
        return np.stack([read_rgb(path, shape) for path in paths], axis=0)
    generator = np.random.default_rng(seed)
    return generator.random((1, 3, shape.height, shape.width), dtype=np.float32)
