from tinymonodepth.quantization.config import build_config_yaml


def test_all_int16_requested_config_matches_x5_contract():
    config = build_config_yaml("/workspace/model.onnx", "/workspace/cal", "/workspace/out", "depth")
    assert 'march: "bayes-e"' in config
    assert "input_type_rt: 'nv12'" in config
    assert "input_space_and_range: 'bt601_video'" in config
    assert "input_type_train: 'rgb'" in config
    assert "input_layout_train: 'NCHW'" in config
    assert "set_Softmax_input_int8,set_Softmax_output_int8,set_all_nodes_int16" in config
    assert "scale_value: 0.003921568627451" in config


def test_int8_config_is_separate_candidate():
    config = build_config_yaml(
        "/workspace/model.onnx", "/workspace/cal", "/workspace/out", "depth", quantized="int8"
    )
    assert "set_all_nodes_int16" not in config
    assert "set_Softmax_input_int8,set_Softmax_output_int8" in config
