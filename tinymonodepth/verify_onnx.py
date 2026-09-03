from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .contracts import DEFAULT_HEIGHT, DEFAULT_WIDTH, ImageShape, parse_imgsz
from .depth_head import configure_depth_export
from .hashing import sha256_file
from .postprocess import decode_depth
from .preprocess import deterministic_batch, image_paths, sample_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare a YOLO26-Depth checkpoint and ONNX outputs.")
    parser.add_argument("--pt", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--manifest", help="Export manifest used to validate profile and shape.")
    parser.add_argument("--images", help="Representative image directory; omitted uses deterministic synthetic input.")
    parser.add_argument("--sample-num", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[DEFAULT_HEIGHT, DEFAULT_WIDTH])
    parser.add_argument("--output", help="JSON parity report path.")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--no-rdk-patch", action="store_true")
    return parser


def _load_torch_model(
    pt_path: Path,
    shape: ImageShape,
    profile: str,
    patch_rdk: bool,
    fuse: bool,
):
    from ultralytics import YOLO

    loaded = YOLO(str(pt_path))
    model = copy.deepcopy(loaded.model).float().eval()
    if fuse:
        model = model.fuse(verbose=False, imgsz=shape.as_hw())
    if patch_rdk:
        from .rdk_patch import patch_model_for_rdk

        patch_model_for_rdk(model)
    configure_depth_export(model, profile)
    return model


def _torch_output(model, batch: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        output = model(torch.from_numpy(batch)).detach().cpu().numpy()
    return output


def _load_onnx_session(onnx_path: Path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"expected one ONNX input, got {len(inputs)}")
    return session


def _onnx_output(session, batch: np.ndarray) -> np.ndarray:
    inputs = session.get_inputs()
    return np.asarray(session.run(None, {inputs[0].name: batch})[0])


def verify(
    pt_path: str | Path,
    onnx_path: str | Path,
    shape: ImageShape,
    profile: str,
    manifest_path: str | Path | None = None,
    image_root: str | Path | None = None,
    sample_num: int = 8,
    seed: int = 42,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    patch_rdk: bool = True,
) -> dict:
    pt_path, onnx_path = Path(pt_path).resolve(), Path(onnx_path).resolve()
    if not pt_path.is_file() or not onnx_path.is_file():
        raise FileNotFoundError(f"missing checkpoint or ONNX: {pt_path}, {onnx_path}")
    manifest = None
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if manifest["profile"] != profile:
            raise ValueError(f"manifest profile {manifest['profile']} does not match requested {profile}")
        if manifest["onnx"]["sha256"] != sha256_file(onnx_path):
            raise ValueError("ONNX hash does not match manifest")
    paths = None
    if image_root:
        paths = sample_paths(image_paths(image_root), sample_num, seed=seed)
    batches = [deterministic_batch([path], shape, seed=seed) for path in paths] if paths else [
        deterministic_batch(None, shape, seed=seed)
    ]
    official_model = _load_torch_model(pt_path, shape, "full", patch_rdk=False, fuse=False)
    exported_model = _load_torch_model(pt_path, shape, profile, patch_rdk=patch_rdk, fuse=True)
    onnx_session = _load_onnx_session(onnx_path)

    def comparison(reference: np.ndarray, actual: np.ndarray) -> dict:
        difference = np.abs(reference - actual)
        denominator = np.maximum(np.abs(reference), 1e-6)
        return {
            "max_abs_error": float(difference.max()),
            "mean_abs_error": float(difference.mean()),
            "max_relative_error": float((difference / denominator).max()),
            "allclose": bool(np.allclose(reference, actual, atol=atol, rtol=rtol)),
        }

    official_results = []
    exported_results = []
    onnx_results = []
    decoded_results = []
    sample_reports = []
    for index, batch in enumerate(batches):
        official_result = _torch_output(official_model, batch)
        exported_torch_result = _torch_output(exported_model, batch)
        onnx_result = _onnx_output(onnx_session, batch)
        if exported_torch_result.shape != onnx_result.shape:
            raise ValueError(
                f"shape mismatch for sample {index}: exported={exported_torch_result.shape}, "
                f"ONNX={onnx_result.shape}"
            )
        if profile == "full":
            decoded_onnx = onnx_result
        else:
            if manifest is None:
                raise ValueError("lowres parity requires --manifest to decode log depth")
            decoded_onnx = decode_depth(onnx_result, manifest)
        if official_result.shape != decoded_onnx.shape:
            raise ValueError(
                f"official shape {official_result.shape} != decoded ONNX shape {decoded_onnx.shape} "
                f"for sample {index}"
            )
        sample_official_comparison = comparison(official_result, decoded_onnx)
        sample_export_comparison = comparison(exported_torch_result, onnx_result)
        sample_finite = bool(np.isfinite(onnx_result).all())
        sample_reports.append(
            {
                "index": index,
                "path": str(paths[index]) if paths else None,
                "input_shape": list(batch.shape),
                "onnx_shape": list(onnx_result.shape),
                "decoded_depth_shape": list(decoded_onnx.shape),
                "official_unpatched_full_vs_decoded_onnx": sample_official_comparison,
                "export_patched_fused_vs_onnx": sample_export_comparison,
                "finite": sample_finite,
                "allclose": bool(
                    sample_finite
                    and sample_official_comparison["allclose"]
                    and sample_export_comparison["allclose"]
                ),
            }
        )
        official_results.append(official_result)
        exported_results.append(exported_torch_result)
        onnx_results.append(onnx_result)
        decoded_results.append(decoded_onnx)

    official_comparison = comparison(np.concatenate(official_results), np.concatenate(decoded_results))
    export_comparison = comparison(np.concatenate(exported_results), np.concatenate(onnx_results))
    finite = all(sample["finite"] for sample in sample_reports)
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "input_shape": list(batches[0].shape),
        "sample_count": len(batches),
        "sample_paths": [str(path) for path in paths] if paths else [],
        "checkpoint": {"path": str(pt_path), "sha256": sha256_file(pt_path)},
        "onnx": {"path": str(onnx_path), "sha256": sha256_file(onnx_path)},
        "onnx_shape": list(onnx_results[0].shape),
        "decoded_depth_shape": list(decoded_results[0].shape),
        "official_unpatched_full_vs_decoded_onnx": official_comparison,
        "export_patched_fused_vs_onnx": export_comparison,
        "samples": sample_reports,
        "allclose": bool(finite and official_comparison["allclose"] and export_comparison["allclose"]),
        "atol": atol,
        "rtol": rtol,
        "finite": finite,
        "rdk_attention_patch": patch_rdk,
        "manifest": str(Path(manifest_path).resolve()) if manifest_path else None,
    }
    if not report["finite"] or not report["allclose"]:
        raise ValueError(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    shape = parse_imgsz(args.imgsz)
    profile = "full"
    if args.manifest:
        profile = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["profile"]
    report = verify(
        pt_path=args.pt,
        onnx_path=args.onnx,
        shape=shape,
        profile=profile,
        manifest_path=args.manifest,
        image_root=args.images,
        sample_num=args.sample_num,
        seed=args.seed,
        atol=args.atol,
        rtol=args.rtol,
        patch_rdk=not args.no_rdk_patch,
    )
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
