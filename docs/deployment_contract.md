# YOLO26-Depth to RDK X5 contract

This document freezes the interface shared by the exporter, Horizon compiler,
and TinyNav runtime. The initial target is the official
`yolo26n-depth.pt` checkpoint at Ultralytics `8.4.130`.

## Artifact gates

| Gate | Artifact or check | What it proves |
| --- | --- | --- |
| P0 | official `.pt` plus SHA-256 | exact source checkpoint identity |
| P1 | float ONNX plus PyTorch parity report | exported graph preserves checkpoint behavior |
| P2 | Horizon quantized ONNX validation | post-training quantization stays within the accepted tolerance |
| P3 | `bayes-e` `.bin` plus `hrt_model_exec` | model loads and runs on the target BPU |
| P4 | TinyNav node benchmark | preprocessing, BPU, postprocessing, and ROS behavior on the board |

No earlier gate implies a later one.

## Input

```text
name: images
shape: [1, 3, 352, 640]
layout: NCHW
float dtype: float32
float color/range: RGB, [0, 1]
Horizon runtime: NV12, BT.601 limited/video range
Horizon input_space_and_range: bt601_video
geometry: identity for native 640x352 frames; otherwise explicit stretch resize
```

Dense depth is tied to image pixels. Letterbox padding is therefore not the
default deployment transform. A runtime that letterboxes must also unpad and
resample the output using the same recorded geometry.

## Canonical full-resolution output

The default `full` profile keeps the official exponentiation, learned global
calibration, and final bilinear resize in the ONNX graph:

```text
name: depth
shape: [1, 1, 352, 640]
layout: NCHW
meaning: positive depth in the checkpoint's output units
```

This is the TinyNav interface candidate because it preserves the same pixel
geometry as the incoming left image and existing dense stereo output. It is a
candidate—not a confirmed X5 result—until Horizon checker, PTQ parity, compiled
runtime, and board benchmark gates pass.

## Optional low-resolution output

The `lowres` export profile removes the final exponentiation,
calibration, and full-resolution resize from the accelerator graph:

```text
name: log_depth
shape: [1, 1, 88, 160]
layout: NCHW
meaning: clamp(raw_log_depth, -4, 5)
```

The export manifest records scalar `cal_a` and `cal_b`. TinyNav reconstructs
the official output in this order:

```text
depth_low = exp(cal_a * log_depth + cal_b)
depth_352x640 = bilinear_resize(depth_low, align_corners=false)
```

This is algebraically equivalent to the official head before the final
bilinear interpolation:

```text
exp(clamp(raw, -4, 5)) ** cal_a * exp(cal_b)
```

TinyNav must inspect the actual output shape and dtype/quantization metadata;
it must not assume that every compiled profile is full resolution. Promote
`lowres` only if it passes matched correctness and gives a useful measured
latency improvement on X5.

## Calibration and compilation

Calibration inputs use representative RGB images in source byte range
`[0,255]`, stored as float32 NCHW. Horizon applies `data_scale=1/255`.
The generated mapper configuration uses:

```text
march: bayes-e
input_type_rt: nv12
input_space_and_range: bt601_video
input_type_train: rgb
input_layout_train: NCHW
compile_mode: latency
optimization: set_Softmax_input_int8;set_Softmax_output_int8;set_all_nodes_int16
```

The default first candidate is **all-int16-requested**, not an all-int16 result.
The explicit Softmax int8 overrides and compiler fallbacks can produce mixed
int8/int16/CPU placement; the generated model and profiler are authoritative.
INT8 is a separate controlled candidate and must pass matched quantized-ONNX
and board-side error checks before promotion.

### Upstream RDK comparison boundary

The D-Robotics `rdk_model_zoo` YOLO26-Depth sample audited at
`7c1eb5393412df1f6d18a97f97c8c086e9ae4b94` is a useful implementation
cross-check, but it is a different deployment profile: square `768x768`
letterbox input, low-resolution calibrated log-depth output, and model-only
performance reporting. It also declares `input_space_and_range: regular`,
whereas this runtime creates BT.601 limited-range NV12 with OpenCV. Do not feed
the same NV12 bytes to both contracts or compare their latency as matched runs.
The upstream sample likewise labels the official checkpoint output as relative
depth and does not publish board accuracy, which reinforces the metric-scale
gate below.

## Metric and license boundaries

The official checkpoint output is a dense positive depth prediction, but a
successful deploy does not establish accuracy for the TinyNav cameras.
Fine-tuned stereo-derived labels remain pseudo-depth until checked against a
disjoint measured reference. Ultralytics code and official weights are
AGPL-3.0 by default; proprietary deployment needs an Enterprise/legal gate.
