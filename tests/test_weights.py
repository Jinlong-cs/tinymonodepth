import json
from pathlib import Path

import pytest

from tinymonodepth.hashing import sha256_file
from tinymonodepth.weights import download_checkpoint


def test_explicit_mirror_requires_sha256(tmp_path: Path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"x" * 100_001)
    with pytest.raises(ValueError, match="requires --sha256"):
        download_checkpoint("yolo26n-depth.pt", tmp_path / "out", url=source.as_uri())


def test_explicit_mirror_is_verified_before_install(tmp_path: Path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"verified" * 20_000)
    expected_sha256 = sha256_file(source)
    checkpoint, record = download_checkpoint(
        "yolo26n-depth.pt",
        tmp_path / "out",
        url=source.as_uri(),
        expected_sha256=expected_sha256,
    )
    assert sha256_file(checkpoint) == expected_sha256
    assert json.loads(record.read_text(encoding="utf-8"))["expected_sha256"] == expected_sha256


def test_existing_mismatched_checkpoint_is_preserved(tmp_path: Path):
    output = tmp_path / "out"
    output.mkdir()
    checkpoint = output / "yolo26n-depth.pt"
    checkpoint.write_bytes(b"existing" * 20_000)
    existing_sha256 = sha256_file(checkpoint)
    record = output / "yolo26n-depth.json"
    record.write_text(json.dumps({"sha256": existing_sha256}), encoding="utf-8")
    original_record = record.read_bytes()

    with pytest.raises(ValueError, match="official checkpoint hash mismatch"):
        download_checkpoint("yolo26n-depth.pt", output)

    assert sha256_file(checkpoint) == existing_sha256
    assert record.read_bytes() == original_record


def test_existing_identity_without_checkpoint_is_preserved(tmp_path: Path):
    output = tmp_path / "out"
    output.mkdir()
    record = output / "yolo26n-depth.json"
    record.write_bytes(b"accepted identity")

    with pytest.raises(FileExistsError, match="identity record exists without checkpoint"):
        download_checkpoint("yolo26n-depth.pt", output)

    assert record.read_bytes() == b"accepted identity"
    assert not (output / "yolo26n-depth.pt").exists()


def test_identity_publish_failure_rolls_back_new_checkpoint(tmp_path: Path, monkeypatch):
    source = tmp_path / "source.pt"
    source.write_bytes(b"verified" * 20_000)
    output = tmp_path / "out"
    record = output / "yolo26n-depth.json"
    original_replace = Path.replace

    def replace_record_then_fail(self, target):
        result = original_replace(self, target)
        if Path(target) == record:
            raise OSError("injected identity publish failure")
        return result

    monkeypatch.setattr(Path, "replace", replace_record_then_fail)
    with pytest.raises(OSError, match="identity publish failure"):
        download_checkpoint(
            "yolo26n-depth.pt",
            output,
            url=source.as_uri(),
            expected_sha256=sha256_file(source),
        )

    assert not (output / "yolo26n-depth.pt").exists()
    assert not record.exists()
