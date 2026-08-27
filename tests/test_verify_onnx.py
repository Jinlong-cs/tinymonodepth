from pathlib import Path

import cv2
import numpy as np
import torch

from tinymonodepth.contracts import ImageShape
from tinymonodepth.verify_onnx import verify


class _MeanDepth(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=1, keepdim=True) + 1.0


def _write_static_batch_one_onnx(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    mean = helper.make_node("ReduceMean", ["images"], ["mean"], axes=[1], keepdims=1)
    one = helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])
    add = helper.make_node("Add", ["mean", "one"], ["depth"])
    graph = helper.make_graph(
        [mean, add],
        "static-batch-one-depth",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("depth", TensorProto.FLOAT, [1, 1, 32, 32])],
        initializer=[one],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.save(model, path)


def test_verify_runs_multiple_images_as_static_batch_one(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test checkpoint identity")
    onnx_path = tmp_path / "model.onnx"
    _write_static_batch_one_onnx(onnx_path)
    images = tmp_path / "images"
    images.mkdir()
    assert cv2.imwrite(str(images / "a.png"), np.zeros((32, 32, 3), dtype=np.uint8))
    assert cv2.imwrite(str(images / "b.png"), np.full((32, 32, 3), 64, dtype=np.uint8))

    monkeypatch.setattr(
        "tinymonodepth.verify_onnx._load_torch_model",
        lambda *_args, **_kwargs: _MeanDepth().eval(),
    )
    report = verify(
        pt_path=checkpoint,
        onnx_path=onnx_path,
        shape=ImageShape(32, 32),
        profile="full",
        image_root=images,
        sample_num=2,
    )

    assert report["sample_count"] == 2
    assert report["input_shape"] == [1, 3, 32, 32]
    assert len(report["samples"]) == 2
    assert all(sample["input_shape"][0] == 1 for sample in report["samples"])
    assert report["finite"]
    assert report["allclose"]
