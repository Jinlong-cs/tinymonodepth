from pathlib import Path

import pytest
from google.protobuf.message import DecodeError

from tinymonodepth.contracts import ImageShape
from tinymonodepth.export_onnx import export_checkpoint


def test_failed_forced_export_preserves_existing_artifacts(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "model.onnx"
    output.write_bytes(b"accepted onnx")
    manifest = tmp_path / "model.export.json"
    manifest.write_bytes(b"accepted manifest")

    monkeypatch.setattr("tinymonodepth.export_onnx._load_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        "tinymonodepth.depth_head.configure_depth_export",
        lambda *_args, **_kwargs: {"cal_a": 1.0, "cal_b": 0.0},
    )
    monkeypatch.setattr(
        "tinymonodepth.export_onnx._export",
        lambda _model, path, *_args, **_kwargs: Path(path).write_bytes(b"invalid onnx"),
    )
    with pytest.raises(DecodeError):
        export_checkpoint(
            pt_path=checkpoint,
            profile="full",
            shape=ImageShape(32, 32),
            output=output,
            manifest=manifest,
            patch_rdk=False,
            allow_nonstandard_size=True,
            force=True,
        )

    assert output.read_bytes() == b"accepted onnx"
    assert manifest.read_bytes() == b"accepted manifest"
