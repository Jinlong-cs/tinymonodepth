from __future__ import annotations

import argparse
import copy
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .contracts import (
    DEFAULT_HEIGHT,
    DEFAULT_IMAGE_SHAPE,
    DEFAULT_INPUT_SPACE_AND_RANGE,
    DEFAULT_OPSET,
    DEFAULT_WIDTH,
    ImageShape,
    parse_imgsz,
)
from .hashing import sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export YOLO26-Depth to a static ONNX graph for RDK X5."
    )
    parser.add_argument(
        "--pt", required=True, help="Official or fine-tuned YOLO26-Depth checkpoint."
    )
    parser.add_argument(
        "--profile",
        choices=("full", "lowres"),
        default="full",
        help="Output contract profile.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[DEFAULT_HEIGHT, DEFAULT_WIDTH],
        help="height width",
    )
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--output", help="Output ONNX path.")
    parser.add_argument(
        "--manifest", help="Output manifest path; defaults next to ONNX."
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device used for tracing."
    )
    parser.add_argument(
        "--no-rdk-patch",
        action="store_true",
        help="Do not replace attention softmax primitives.",
    )
    parser.add_argument(
        "--allow-nonstandard-size",
        action="store_true",
        help="Allow dimensions other than 352x640.",
    )
    return parser


def _output_path(
    pt_path: Path, output: str | None, profile: str, shape: ImageShape
) -> Path:
    if output:
        return Path(output).resolve()
    suffix = "full" if profile == "full" else "lowres"
    return pt_path.with_name(
        f"{pt_path.stem}_{suffix}_{shape.height}x{shape.width}.onnx"
    ).resolve()


def _load_model(pt_path: Path, device: str, shape: ImageShape):
    from ultralytics import YOLO

    loaded = YOLO(str(pt_path))
    if loaded.task != "depth":
        raise ValueError(f"checkpoint task must be depth, got {loaded.task!r}")
    model = copy.deepcopy(loaded.model).to(device)
    model.eval()
    model.float()
    return model.fuse(verbose=False, imgsz=shape.as_hw())


def _export(
    model, output_path: Path, shape: ImageShape, opset: int, profile: str
) -> None:
    import torch

    dummy = torch.zeros(
        shape.as_nchw(), dtype=torch.float32, device=next(model.parameters()).device
    )
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            input_names=["images"],
            output_names=["depth" if profile == "full" else "log_depth"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def _onnx_contract(path: Path) -> tuple[list[int], list[int], str, str]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    if model.ir_version > 7:
        raise ValueError(
            f"Horizon v1.2.8 requires ONNX IR <= 7, got {model.ir_version}"
        )
    opsets = {
        item.domain or "ai.onnx": int(item.version) for item in model.opset_import
    }
    if opsets != {"ai.onnx": DEFAULT_OPSET}:
        raise ValueError(
            f"Horizon v1.2.8 contract requires ONNX opset 11 only, got {opsets}"
        )
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"expected one input and one output, got {len(graph.input)} and {len(graph.output)}"
        )

    def shape_of(value_info):
        dimensions = value_info.type.tensor_type.shape.dim
        result = []
        for dimension in dimensions:
            if dimension.dim_value == 0:
                raise ValueError(
                    f"dynamic dimension is not allowed in {value_info.name}"
                )
            result.append(int(dimension.dim_value))
        return result

    input_shape = shape_of(graph.input[0])
    output_shape = shape_of(graph.output[0])
    input_type = onnx.TensorProto.DataType.Name(
        graph.input[0].type.tensor_type.elem_type
    )
    output_type = onnx.TensorProto.DataType.Name(
        graph.output[0].type.tensor_type.elem_type
    )
    return input_shape, output_shape, input_type, output_type


def _onnx_graph_summary(path: Path) -> dict:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    operator_counts: dict[str, int] = {}
    for node in model.graph.node:
        operator_counts[node.op_type] = operator_counts.get(node.op_type, 0) + 1
    return {
        "ir_version": int(model.ir_version),
        "opsets": {
            item.domain or "ai.onnx": int(item.version) for item in model.opset_import
        },
        "node_count": len(model.graph.node),
        "operator_counts": dict(sorted(operator_counts.items())),
    }


def export_checkpoint(
    pt_path: str | Path,
    profile: str = "full",
    shape: ImageShape = DEFAULT_IMAGE_SHAPE,
    opset: int = DEFAULT_OPSET,
    output: str | Path | None = None,
    manifest: str | Path | None = None,
    device: str = "cpu",
    patch_rdk: bool = True,
    allow_nonstandard_size: bool = False,
) -> tuple[Path, Path]:
    pt_path = Path(pt_path).resolve()
    if not pt_path.is_file():
        raise FileNotFoundError(pt_path)
    if not allow_nonstandard_size and (
        shape.height != DEFAULT_HEIGHT or shape.width != DEFAULT_WIDTH
    ):
        raise ValueError(
            "the X5 contract requires --imgsz 352 640; pass --allow-nonstandard-size explicitly"
        )
    if opset != DEFAULT_OPSET:
        raise ValueError(
            f"Horizon v1.2.8 contract requires --opset {DEFAULT_OPSET}, got {opset}"
        )

    output_path = _output_path(pt_path, str(output) if output else None, profile, shape)
    manifest_path = (
        Path(manifest).resolve()
        if manifest
        else output_path.with_suffix(".export.json")
    )
    if output_path.suffix.lower() != ".onnx":
        raise ValueError(f"--output must use the .onnx suffix: {output_path}")
    if output_path == manifest_path:
        raise ValueError("ONNX and export manifest paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "export artifacts must use fresh paths; refusing to overwrite "
            f"{output_path} or {manifest_path}"
        )

    with tempfile.NamedTemporaryFile(
        prefix=f".{output_path.stem}.",
        suffix=".onnx",
        dir=output_path.parent,
        delete=False,
    ) as temporary:
        temporary_output_path = Path(temporary.name)
    temporary_manifest_path: Path | None = None
    try:
        model = _load_model(pt_path, device, shape)
        if patch_rdk:
            from .rdk_patch import patch_model_for_rdk

            patch_model_for_rdk(model)
        from .depth_head import configure_depth_export

        calibration = configure_depth_export(model, profile)
        _export(model, temporary_output_path, shape, opset, profile)
        input_shape, output_shape, input_type, output_type = _onnx_contract(
            temporary_output_path
        )
        expected_output = (
            [1, 1, shape.height, shape.width]
            if profile == "full"
            else [1, 1, shape.height // 4, shape.width // 4]
        )
        if input_shape != shape.as_nchw():
            raise ValueError(
                f"unexpected input shape {input_shape}, expected {shape.as_nchw()}"
            )
        if output_shape != expected_output:
            raise ValueError(
                f"unexpected {profile} output shape {output_shape}, expected {expected_output}"
            )
        graph_summary = _onnx_graph_summary(temporary_output_path)
        manifest_data = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "profile": profile,
            "source_checkpoint": str(pt_path),
            "source_checkpoint_sha256": sha256_file(pt_path),
            "ultralytics_version": __import__("ultralytics").__version__,
            "input": {
                "name": "images",
                "shape": input_shape,
                "layout": "NCHW",
                "dtype": input_type,
                "color": "RGB",
                "range": "0..1",
                "runtime_format": "NV12",
                "runtime_space_and_range": DEFAULT_INPUT_SPACE_AND_RANGE,
                "geometry": "identity 640x352; any resize must be recorded by consumer",
            },
            "output": {
                "name": "depth" if profile == "full" else "log_depth",
                "shape": output_shape,
                "layout": "NCHW",
                "dtype": output_type,
                "meaning": "positive depth in model units"
                if profile == "full"
                else "clamp(raw_log_depth, -4, 5)",
                "quantization": "float ONNX; Horizon dtype/scale must be read from compiled tensor properties",
            },
            "calibration": {
                **calibration,
                "formula": "exp(cal_a * log_depth + cal_b)"
                if profile == "lowres"
                else "already applied in graph",
                "log_clamp": [-4.0, 5.0],
                "resize": "bilinear align_corners=False"
                if profile == "lowres"
                else "none; graph output is full resolution",
            },
            "onnx": {
                "path": str(output_path),
                "sha256": sha256_file(temporary_output_path),
                "opset": opset,
                **graph_summary,
                "rdk_attention_patch": patch_rdk,
                "static": True,
            },
            "license": "AGPL-3.0",
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{manifest_path.name}.",
            dir=manifest_path.parent,
            delete=False,
        ) as temporary_manifest:
            temporary_manifest.write(
                json.dumps(manifest_data, indent=2, sort_keys=True) + "\n"
            )
            temporary_manifest_path = Path(temporary_manifest.name)
        try:
            temporary_output_path.replace(output_path)
            temporary_manifest_path.replace(manifest_path)
        except Exception:
            # Fresh destination paths let us roll back a handled filesystem
            # failure without risking a previously accepted export. Remove
            # both targets because replace may have moved a file before the
            # injected/reporting failure became visible to this process.
            manifest_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)
            raise
    finally:
        temporary_output_path.unlink(missing_ok=True)
        if temporary_manifest_path is not None:
            temporary_manifest_path.unlink(missing_ok=True)
    return output_path, manifest_path


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    shape = parse_imgsz(args.imgsz)
    output_path, manifest_path = export_checkpoint(
        pt_path=args.pt,
        profile=args.profile,
        shape=shape,
        opset=args.opset,
        output=args.output,
        manifest=args.manifest,
        device=args.device,
        patch_rdk=not args.no_rdk_patch,
        allow_nonstandard_size=args.allow_nonstandard_size,
    )
    print(f"ONNX: {output_path}")
    print(f"Manifest: {manifest_path}")
    print(f"SHA256: {sha256_file(output_path)}")


if __name__ == "__main__":
    main()
