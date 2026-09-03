import pytest

from tinymonodepth.contracts import ImageShape, parse_imgsz
from tinymonodepth.export_onnx import _onnx_contract


def test_default_shape_contract():
    shape = ImageShape()
    assert shape.as_nchw() == [1, 3, 352, 640]


def test_parse_imgsz_accepts_square_or_height_width():
    assert parse_imgsz([640]) == ImageShape(640, 640)
    assert parse_imgsz([352, 640]) == ImageShape(352, 640)


@pytest.mark.parametrize("values", ([352, 640, 3], [351, 640], [16, 16]))
def test_parse_imgsz_rejects_invalid_geometry(values):
    with pytest.raises(ValueError):
        parse_imgsz(values)


def test_onnx_contract_rejects_new_ir_or_opset(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node("Identity", ["images"], ["depth"])
    graph = helper.make_graph(
        [node],
        "bad-contract",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("depth", TensorProto.FLOAT, [1, 3, 32, 32])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    path = tmp_path / "bad.onnx"
    onnx.save(model, path)
    with pytest.raises(ValueError, match="IR <= 7|opset 11"):
        _onnx_contract(path)
