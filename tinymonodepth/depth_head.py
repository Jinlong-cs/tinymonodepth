from __future__ import annotations

import types

import torch


def _raw_log_depth_forward(self, features):
    projected = [self.proj[index](features[index]) for index in range(self.nl)]
    output = projected[-1]
    for index in range(self.nl - 2, -1, -1):
        output = torch.nn.functional.interpolate(output, scale_factor=2, mode="bilinear", align_corners=True)
        output = output + projected[index]
        output = self.refine[index](output)
    output = self.head(output)
    return output.clamp(-4.0, 5.0)


def patch_depth_head_for_lowres(model: torch.nn.Module) -> dict[str, float]:
    """Expose clamped log depth before exp/calibration/full-resolution resize."""
    from ultralytics.nn.modules.head import Depth

    heads = [module for module in model.modules() if isinstance(module, Depth)]
    if len(heads) != 1:
        raise ValueError(f"expected exactly one Depth head, found {len(heads)}")
    head = heads[0]
    calibration = {"cal_a": float(head.cal_a.detach().cpu().item()), "cal_b": float(head.cal_b.detach().cpu().item())}
    head.forward = types.MethodType(_raw_log_depth_forward, head)
    return calibration


def configure_depth_export(model: torch.nn.Module, profile: str) -> dict[str, float]:
    """Configure official full output or low-resolution host-postprocessed output."""
    from ultralytics.nn.modules.head import Depth

    heads = [module for module in model.modules() if isinstance(module, Depth)]
    if len(heads) != 1:
        raise ValueError(f"expected exactly one Depth head, found {len(heads)}")
    head = heads[0]
    calibration = {"cal_a": float(head.cal_a.detach().cpu().item()), "cal_b": float(head.cal_b.detach().cpu().item())}
    if profile == "full":
        head.export = True
    elif profile == "lowres":
        patch_depth_head_for_lowres(model)
    else:
        raise ValueError(f"unsupported profile: {profile}")
    head.format = "onnx"
    return calibration
