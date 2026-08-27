# TinyMonoDepth Agent Rules

These instructions apply to the whole repository.

## Scope

- This repository owns the official YOLO26-Depth checkpoint to ONNX to
  Horizon RDK X5 artifact pipeline.
- Runtime ROS integration belongs in `DiscoverRobotics/tinynav`.
- DiscoverStereo capture, labels, and future `DiscoverMono` conversion do not
  belong here. Do not edit or convert those datasets from this repository.

## Fixed deployment contract

- Deployment input is one `640x352` image (`NCHW 1x3x352x640`).
- Float training/export input is RGB `float32` scaled by `1/255`.
- Horizon runtime input is NV12 (`bayes-e`) with
  `input_space_and_range=bt601_video`. Producers must use the same BT.601
  limited/video-range conversion; full-range NV12 is a different contract.
- `--quantized int16` is an all-int16-requested mapper policy, not proof of an
  all-int16 graph. Record the compiler's actual int8/int16/CPU placement.
- The canonical TinyNav profile emits full-resolution depth with shape
  `NCHW 1x1x352x640`. Runtime code must still query tensor properties rather
  than hard-code this shape.
- The optional low-resolution profile emits clamped log depth at
  `NCHW 1x1x88x160`; runtime must apply manifest calibration, exponentiate,
  and bilinearly resize. Do not promote it until matched X5 validation.
- Do not silently change shape, color order, normalization, output semantics,
  calibration, precision, or postprocess. Update the contract and consumers
  together when one of these changes.

## Evidence and safety

- Keep PyTorch, float ONNX parity, Horizon quantized ONNX, compiled `.bin`,
  X5 runtime, and ROS end-to-end results as separate gates.
- A successful export or compile is not an X5 latency or correctness result.
- Record exact source commit/version, checkpoint hash, ONNX hash, compiler
  image, config hash, calibration manifest hash, board identity, and command.
- Preserve existing artifacts and dirty worktrees. Use new candidate output
  directories and fail if a destination is non-empty.
- Never commit checkpoints, ONNX files, Horizon binaries, calibration tensors,
  datasets, credentials, raw logs, or benchmark dumps.

## Code quality

- Keep top-level scripts thin; reusable behavior belongs under
  `tinymonodepth/`.
- Prefer explicit arguments, deterministic sampling, typed functions, and
  fail-fast validation over hidden defaults or fallback behavior.
- Re-read files before changing them and keep changes scoped.
- Run `python -m compileall`, `pytest`, and CLI `--help` smoke checks for Python
  changes. Run real export/parity and Horizon checks when their dependencies
  and hardware are available, and report any unrun gate explicitly.

## Licensing

Ultralytics source and official weights are AGPL-3.0 by default. Keep this
repository AGPL-compatible. Closed-source product use requires a separate
Ultralytics Enterprise/legal decision; exporting or compiling a checkpoint
does not remove that obligation.
