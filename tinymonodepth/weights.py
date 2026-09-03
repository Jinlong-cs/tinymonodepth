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
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
KNOWN_SHA256 = {
    (DEFAULT_RELEASE, "yolo26n-depth.pt"): "befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and identify an official YOLO26-Depth checkpoint.")
    parser.add_argument("--model", default="yolo26n-depth.pt", help="Official checkpoint filename.")
    parser.add_argument("--output-dir", default="artifacts/weights", help="Destination directory.")
    parser.add_argument("--release", default=DEFAULT_RELEASE, help="Ultralytics assets release tag.")
    parser.add_argument("--url", help="Optional explicit checkpoint URL for an audited mirror.")
    parser.add_argument("--sha256", dest="expected_sha256", help="Required SHA-256 for an explicit URL or unpinned asset.")
    return parser


def _validate_model_name(model: str) -> str:
    name = Path(model).name
    if name != model or not MODEL_PATTERN.fullmatch(name):
        raise ValueError("--model must be an official yolo26{n,s,m,l,x}-depth.pt filename")
    return name


def _resolve_expected_sha256(
    release: str,
    model: str,
    url: str | None,
    expected_sha256: str | None,
) -> str:
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if not SHA256_PATTERN.fullmatch(expected_sha256):
            raise ValueError("--sha256 must contain exactly 64 hexadecimal characters")
    known_sha256 = KNOWN_SHA256.get((release, model)) if url is None else None
    if known_sha256 and expected_sha256 and expected_sha256 != known_sha256:
        raise ValueError(
            f"provided SHA-256 conflicts with the pinned official hash for {release}/{model}: "
            f"expected {known_sha256}, got {expected_sha256}"
        )
    resolved = expected_sha256 or known_sha256
    if resolved is None:
        reason = "an explicit URL" if url else f"unpinned asset {release}/{model}"
        raise ValueError(f"{reason} requires --sha256")
    return resolved


def download_checkpoint(
    model: str,
    output_dir: str | Path,
    release: str = DEFAULT_RELEASE,
    url: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[Path, Path]:
    model = _validate_model_name(model)
    expected_sha256 = _resolve_expected_sha256(release, model, url, expected_sha256)
    output_root = Path(output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint = output_root / model
    record = checkpoint.with_suffix(".json")
    if checkpoint.exists() or record.exists():
        if not checkpoint.exists():
            raise FileExistsError(f"identity record exists without checkpoint: {record}")
        if not record.exists():
            raise FileExistsError(f"checkpoint exists without identity record: {checkpoint}")
        stored = json.loads(record.read_text(encoding="utf-8"))
        actual_sha256 = sha256_file(checkpoint)
        if stored.get("sha256") != actual_sha256:
            raise ValueError(f"checkpoint hash does not match identity record: {checkpoint}")
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"official checkpoint hash mismatch for {release}/{model}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        return checkpoint, record

    source_url = url or f"https://github.com/{DEFAULT_REPOSITORY}/releases/download/{release}/{model}"
    with tempfile.NamedTemporaryFile(prefix=f".{model}.", dir=output_root, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    temporary_record_path: Path | None = None
    try:
        urllib.request.urlretrieve(source_url, temporary_path)
        if temporary_path.stat().st_size < 100_000:
            raise ValueError(f"downloaded checkpoint is unexpectedly small: {temporary_path.stat().st_size} bytes")
        downloaded_sha256 = sha256_file(temporary_path)
        if downloaded_sha256 != expected_sha256:
            raise ValueError(
                f"checkpoint hash mismatch for {release}/{model}: "
                f"expected {expected_sha256}, got {downloaded_sha256}"
            )
        identity = {
            "model": model,
            "source_url": source_url,
            "release": release,
            "sha256": downloaded_sha256,
            "expected_sha256": expected_sha256,
            "bytes": temporary_path.stat().st_size,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "license": "AGPL-3.0",
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{record.name}.",
            dir=output_root,
            delete=False,
        ) as temporary_record:
            temporary_record.write(json.dumps(identity, indent=2, sort_keys=True) + "\n")
            temporary_record_path = Path(temporary_record.name)
        try:
            temporary_path.replace(checkpoint)
            temporary_record_path.replace(record)
        except Exception:
            # Both destinations were required to be fresh before publishing.
            # Remove both because replace may have moved a file before the
            # injected/reporting failure became visible to this process.
            record.unlink(missing_ok=True)
            checkpoint.unlink(missing_ok=True)
            raise
    finally:
        temporary_path.unlink(missing_ok=True)
        if temporary_record_path is not None:
            temporary_record_path.unlink(missing_ok=True)
    return checkpoint, record


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    checkpoint, record = download_checkpoint(
        model=args.model,
        output_dir=args.output_dir,
        release=args.release,
        url=args.url,
        expected_sha256=args.expected_sha256,
    )
    print(f"Checkpoint: {checkpoint}")
    print(f"Identity: {record}")
    print(f"SHA256: {sha256_file(checkpoint)}")


if __name__ == "__main__":
    main()
