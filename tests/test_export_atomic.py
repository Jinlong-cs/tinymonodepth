from pathlib import Path

import pytest

from tinymonodepth.contracts import ImageShape
from tinymonodepth.export_onnx import export_checkpoint


def test_existing_export_pair_is_never_overwritten(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "model.onnx"
    output.write_bytes(b"accepted onnx")
    manifest = tmp_path / "model.export.json"
    manifest.write_bytes(b"accepted manifest")

    with pytest.raises(FileExistsError, match="fresh paths"):
        export_checkpoint(
            pt_path=checkpoint,
            output=output,
            manifest=manifest,
        )

    assert output.read_bytes() == b"accepted onnx"
    assert manifest.read_bytes() == b"accepted manifest"


def test_sidecar_publish_failure_rolls_back_new_onnx(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "model.onnx"
    manifest = tmp_path / "model.export.json"

    monkeypatch.setattr("tinymonodepth.export_onnx._load_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        "tinymonodepth.depth_head.configure_depth_export",
        lambda *_args, **_kwargs: {"cal_a": 1.0, "cal_b": 0.0},
    )
    monkeypatch.setattr(
        "tinymonodepth.export_onnx._export",
        lambda _model, path, *_args, **_kwargs: Path(path).write_bytes(b"candidate onnx"),
    )
    monkeypatch.setattr(
        "tinymonodepth.export_onnx._onnx_contract",
        lambda *_args, **_kwargs: ([1, 3, 32, 32], [1, 1, 32, 32], "FLOAT", "FLOAT"),
    )
    monkeypatch.setattr("tinymonodepth.export_onnx._onnx_graph_summary", lambda *_args, **_kwargs: {})
    original_replace = Path.replace

    def replace_manifest_then_fail(self, target):
        result = original_replace(self, target)
        if Path(target) == manifest:
            raise OSError("injected sidecar publish failure")
        return result

    monkeypatch.setattr(Path, "replace", replace_manifest_then_fail)
    with pytest.raises(OSError, match="sidecar publish failure"):
        export_checkpoint(
            pt_path=checkpoint,
            profile="full",
            shape=ImageShape(32, 32),
            output=output,
            manifest=manifest,
            patch_rdk=False,
            allow_nonstandard_size=True,
        )

    assert not output.exists()
    assert not manifest.exists()
