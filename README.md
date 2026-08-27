# TinyMonoDepth

TinyMonoDepth is the model-side deployment repository for running official or
fine-tuned Ultralytics YOLO26-Depth checkpoints on Horizon RDK X5. It provides
a reproducible chain from checkpoint identity through ONNX parity and Horizon
compilation. The ROS 2 runtime lives in
[`DiscoverRobotics/tinynav`](https://github.com/DiscoverRobotics/tinynav).

The current source pin is Ultralytics `8.4.130` (audited upstream commit
`4b39631bbd59ebc9fb71d2fc524549809b278a1e`); the first deployment target is
`yolo26n-depth.pt` with SHA-256
`befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9`
and a fixed `640x352` input. Generated weights, ONNX files, compiler artifacts,
calibration tensors, and benchmark logs stay outside Git.

## What is included

- official checkpoint download with a SHA-256 sidecar;
- frozen front-only metric-scale fine-tuning with a hash-bearing run manifest;
- raw, unaligned checkpoint evaluation and epoch ranking at deployment geometry;
- canonical full-resolution and optional low-resolution static ONNX profiles;
- PyTorch-versus-ONNX numerical parity;
- deterministic calibration preprocessing;
- Horizon `bayes-e` checker, all-int16-requested/INT8 PTQ, and `.bin` compilation;
- machine-readable export and compile manifests.

DiscoverMonoDepth conversion remains outside this repository. Training fails
closed unless its YAML declares `camera_scope: front-only`; generated datasets,
checkpoints, and evaluation reports remain external artifacts.

## Environment

```bash
git clone https://github.com/Jinlong-cs/tinymonodepth.git
cd tinymonodepth
uv venv
uv sync --extra dev
```

The Horizon compiler runs in D-Robotics' x86 toolchain image. Docker must be
available on the compile host:

```text
registry.d-robotics.cc/deliver/hub.hobot.cc/aitools/
ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
```

That v1.2.8 toolchain contract requires static ONNX graphs at opset 11 with
IR version no newer than 7. The exporter validates those properties and fails
closed before writing its manifest.

## 1. Download the official checkpoint

```bash
uv run python download_weights.py \
  --model yolo26n-depth.pt \
  --output-dir artifacts/weights
```

The command writes the checkpoint and `<checkpoint>.json` identity record.
An explicit `--url` or an official asset without a built-in pin also requires
`--sha256`; downloads are verified in a temporary file before installation.

## 2. Fine-tune and select the raw-scale checkpoint

The main lane intentionally uses `dlam=0.0` so mean log-scale error is trained,
rather than the upstream scale-invariant `dlam=1.0` default. It freezes 100
epochs at `imgsz=768`, rectangular batches, `AdamW` at `1e-4`, seed 42, one
checkpoint per epoch, and zero geometric augmentation. Because the upstream
training loss supervises depth before its eval-only calibration buffers, the
wrapper records and resets the official checkpoint's inherited `cal_a/cal_b`
to identity before training. This prevents every raw epoch checkpoint from
silently applying the old pretraining scale. The output directory must not
exist. Batch size, workers, and device remain explicit machine choices.

```bash
uv run python train_depth.py \
  --model artifacts/weights/yolo26n-depth.pt \
  --data /absolute/path/to/DiscoverMonoDepth/dataset-front.yaml \
  --output-dir /absolute/fresh/path/runs/front_metric_r01 \
  --device 0 --optimizer AdamW --lr0 1e-4 \
  --batch 16 --workers 8 --dlam 0.0
```

Ultralytics `best.pt` is selected using per-image median-aligned delta1 before
automatic scale calibration, so it is not called the raw-scale best. Rank the
saved epoch checkpoints without per-image alignment, using the X5 deployment
input geometry, and copy the hash-verified raw-EPE winner instead:

```bash
uv run python evaluate_depth.py \
  /absolute/fresh/path/runs/front_metric_r01/weights \
  --data /absolute/path/to/DiscoverMonoDepth/dataset-front.yaml \
  --split val --imgsz 352 640 --device 0 --batch 8 \
  --output-dir /absolute/fresh/path/eval/front_metric_r01

uv run python inspect_checkpoint.py \
  /absolute/fresh/path/eval/front_metric_r01/raw_epe_best.pt
```

The evaluator uses Ultralytics `Results.depth.data`, applies no median or scale
fit, and reports pixel-pooled and per-image EPE/RMSE/AbsRel/delta/bias/scale/
coverage plus 0.2–2, 2–5, 5–8 m buckets and per-scene summaries. Non-finite or
non-positive predictions are scored as 8 m rather than dropped. A pseudo-depth
test set measures teacher agreement; a physical metric claim still requires an
untouched measured test set.

## 3. Export the canonical X5 candidate

```bash
uv run python export_onnx.py \
  --pt artifacts/weights/yolo26n-depth.pt \
  --profile full \
  --imgsz 352 640 \
  --output artifacts/onnx/yolo26n_depth_full_352x640.onnx
```

`full` emits `[1,1,352,640]` positive depth with the checkpoint calibration
already applied. The adjacent export manifest records exact tensor semantics.
The optional `--profile lowres` emits `[1,1,88,160]` clamped log depth and
requires the manifest-defined host postprocess. It is not preferred until a
matched X5 result proves a useful benefit.

## 4. Verify float ONNX parity

```bash
uv run python verify_onnx.py \
  --pt artifacts/weights/yolo26n-depth.pt \
  --onnx artifacts/onnx/yolo26n_depth_full_352x640.onnx \
  --manifest artifacts/onnx/yolo26n_depth_full_352x640.export.json \
  --output artifacts/onnx/parity.json
```

With no `--images`, the smoke uses deterministic synthetic frames. Add a
representative image directory before accepting parity for deployment.
The report contains two checks: untouched official PyTorch full-depth versus
the decoded ONNX result, and the patched/fused export model versus the raw ONNX
tensor. For `lowres`, decoding uses the manifest calibration and bilinear
upsampling before the first comparison.

## 5. Prepare or run Horizon compilation

Use ordinary RGB images for calibration; depth labels are not needed for PTQ.
The default strict preprocessing requires native `640x352` images.
The generated Horizon input contract is NV12 with
`input_space_and_range=bt601_video`; the board-side producer must therefore
emit BT.601 limited/video-range NV12 rather than full-range NV12.

```bash
uv run python compile_x5.py \
  --workspace "$PWD" \
  --onnx artifacts/onnx/yolo26n_depth_full_352x640.onnx \
  --export-manifest artifacts/onnx/yolo26n_depth_full_352x640.export.json \
  --cal-images /absolute/path/inside/workspace/calibration_images \
  --output-dir artifacts/x5/yolo26n_depth_int16 \
  --quantized int16
```

Add `--prepare-only` to generate calibration tensors/config/manifests and print
the Docker commands without launching the toolchain. The output directory must
be new or empty, which protects accepted candidates from accidental overwrite.
An externally executed printed command does not change a `prepared` manifest
into a completed one; only a non-prepare invocation managed by `compile_x5.py`
writes `status=compiled` and final artifact/log hashes.

The final directory retains `config.yaml`, calibration provenance, checker and
mapper logs, the quantized ONNX (when emitted), the compiled `.bin`, and a
hash-bearing `compile_manifest.json`.

## D-Robotics reference implementation

D-Robotics also publishes an RDK X5 YOLO26-Depth sample in
[`rdk_model_zoo`](https://github.com/D-Robotics/rdk_model_zoo/tree/7c1eb5393412df1f6d18a97f97c8c086e9ae4b94/samples/vision/yolo26_depth).
At the audited commit it uses a square `768x768` input, returns low-resolution
calibrated log depth, and reports `23.194 ms` model-only latency for YOLO26n.
TinyMonoDepth keeps a separate `640x352` camera-native contract, so artifacts
and performance numbers from the two pipelines are not interchangeable.

## Contract and acceptance

See [the deployment contract](docs/deployment_contract.md). In particular:

- float ONNX parity is not Horizon quantization parity;
- a compiled `.bin` is not an X5 benchmark;
- BPU-only, preprocess/infer/postprocess, and ROS end-to-end latency are
  separate numbers;
- the official checkpoint is not camera-specific metric validation.

## License

This repository is AGPL-3.0. Ultralytics source and official weights are also
AGPL-3.0 by default. Closed-source robot/product use requires a separate
Ultralytics Enterprise agreement or legal approval; ONNX/Horizon conversion
does not remove that obligation.
