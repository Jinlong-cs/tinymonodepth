from __future__ import annotations

from pathlib import Path

from ..contracts import DEFAULT_INPUT_SPACE_AND_RANGE


def optimization_directives(quantized: str) -> str:
    if quantized not in {"int8", "int16"}:
        raise ValueError(f"unsupported quantization mode: {quantized}")
    return (
        "set_Softmax_input_int8;set_Softmax_output_int8;set_all_nodes_int16"
        if quantized == "int16"
        else "set_Softmax_input_int8;set_Softmax_output_int8"
    )


def build_config_yaml(
    onnx_model: str,
    cal_data_dir: str,
    working_dir: str,
    output_model_file_prefix: str,
    jobs: int = 8,
    optimize_level: str = "O3",
    quantized: str = "int16",
) -> str:
    optimization = optimization_directives(quantized)
    return f"""model_parameters:
  onnx_model: '{onnx_model}'
  march: "bayes-e"
  layer_out_dump: False
  working_dir: '{working_dir}'
  output_model_file_prefix: '{output_model_file_prefix}'
input_parameters:
  input_name: ''
  input_type_rt: 'nv12'
  input_space_and_range: '{DEFAULT_INPUT_SPACE_AND_RANGE}'
  input_type_train: 'rgb'
  input_layout_train: 'NCHW'
  norm_type: 'data_scale'
  scale_value: 0.003921568627451
calibration_parameters:
  cal_data_dir: '{cal_data_dir}'
  cal_data_type: 'float32'
  calibration_type: 'default'
  optimization: {optimization}
compiler_parameters:
  jobs: {jobs}
  compile_mode: 'latency'
  debug: true
  optimize_level: '{optimize_level}'
"""


def write_config(path: str | Path, **kwargs) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_config_yaml(**kwargs), encoding="utf-8")
    return path
