from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .hashing import sha256_file

DEFAULT_RELEASE = "v8.4.0"
DEFAULT_REPOSITORY = "ultralytics/assets"
MODEL_PATTERN = re.compile(r"^yolo26[nsmlx]-depth\.pt$")
KNOWN_SHA256 = {
    (DEFAULT_RELEASE, "yolo26n-depth.pt"): "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and identify an official YOLO26-Depth checkpoint.")
    parser.add_argument("--model", default="yolo26n-depth.pt", help="Official checkpoint filename.")
    parser.add_argument("--output-dir", default="artifacts/weights", help="Destination directory.")
    parser.add_argument("--release", default=DEFAULT_RELEASE, help="Ultralytics assets release tag.")
    parser.add_argument("--url", help="Optional explicit checkpoint URL for an audited mirror.")
    parser.add_argument("--force", action="store_true", help="Replace an existing checkpoint after validation.")
    return parser


def _validate_model_name(model: str) -> str:
    name = Path(model).name
    if name != model or not MODEL_PATTERN.fullmatch(name):
        raise ValueError("--model must be an official yolo26{n,s,m,l,x}-depth.pt filename")
    return name


def download_checkpoint(
    model: str,
    output_dir: str | Path,
    release: str = DEFAULT_RELEASE,
    url: str | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    model = _validate_model_name(model)
    output_root = Path(output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint = output_root / model
    record = checkpoint.with_suffix(".json")
    if checkpoint.exists() and not force:
        if not record.exists():
            raise FileExistsError(f"checkpoint exists without identity record: {checkpoint}")
        stored = json.loads(record.read_text(encoding="utf-8"))
        actual_sha256 = sha256_file(checkpoint)
        if stored.get("sha256") != actual_sha256:
            raise ValueError(f"checkpoint hash does not match identity record: {checkpoint}")
        expected_sha256 = KNOWN_SHA256.get((release, model)) if url is None else None
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ValueError(
                f"official checkpoint hash mismatch for {release}/{model}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        return checkpoint, record

    source_url = url or f"https://github.com/{DEFAULT_REPOSITORY}/releases/download/{release}/{model}"
    with tempfile.NamedTemporaryFile(prefix=f".{model}.", dir=output_root, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        urllib.request.urlretrieve(source_url, temporary_path)
        if temporary_path.stat().st_size < 100_000:
            raise ValueError(f"downloaded checkpoint is unexpectedly small: {temporary_path.stat().st_size} bytes")
        temporary_path.replace(checkpoint)
    finally:
        temporary_path.unlink(missing_ok=True)

    downloaded_sha256 = sha256_file(checkpoint)
    expected_sha256 = KNOWN_SHA256.get((release, model)) if url is None else None
    if expected_sha256 and downloaded_sha256 != expected_sha256:
        checkpoint.unlink(missing_ok=True)
        record.unlink(missing_ok=True)
        raise ValueError(
            f"official checkpoint hash mismatch for {release}/{model}: "
            f"expected {expected_sha256}, got {downloaded_sha256}"
        )
    identity = {
        "model": model,
        "source_url": source_url,
        "release": release,
        "sha256": downloaded_sha256,
        "expected_sha256": expected_sha256,
        "bytes": checkpoint.stat().st_size,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "license": "AGPL-3.0",
    }
    record.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return checkpoint, record


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    checkpoint, record = download_checkpoint(
        model=args.model,
        output_dir=args.output_dir,
        release=args.release,
        url=args.url,
        force=args.force,
    )
    print(f"Checkpoint: {checkpoint}")
    print(f"Identity: {record}")
    print(f"SHA256: {sha256_file(checkpoint)}")


if __name__ == "__main__":
    main()
