import copy

import numpy as np
import torch

from tinymonodepth.depth_head import configure_depth_export
from tinymonodepth.postprocess import decode_depth


def test_lowres_profile_reconstructs_full_profile():
    from ultralytics.nn.modules.head import Depth

    torch.manual_seed(0)
    full = Depth(c_mid=16, ch=(16, 32, 64)).eval()
    lowres = copy.deepcopy(full).eval()
    configure_depth_export(full, "full")
    calibration = configure_depth_export(lowres, "lowres")
    features = [torch.randn(1, 16, 8, 16), torch.randn(1, 32, 4, 8), torch.randn(1, 64, 2, 4)]
    with torch.no_grad():
        full_output = full(features).numpy()
        lowres_output = lowres(features).numpy()
    manifest = {
        "profile": "lowres",
        "input": {"shape": [1, 3, 64, 128]},
        "output": {"shape": [1, 1, 16, 32]},
        "calibration": {**calibration, "log_clamp": [-4.0, 5.0]},
    }
    reconstructed = decode_depth(lowres_output, manifest)
    np.testing.assert_allclose(reconstructed, full_output, rtol=1e-5, atol=1e-5)


def test_lowres_profile_clamps_log_depth_before_calibration():
    raw = np.array([[[[-4.5, 5.5]]]], dtype=np.float32)
    manifest = {
        "profile": "lowres",
        "input": {"shape": [1, 3, 1, 2]},
        "output": {"shape": [1, 1, 1, 2]},
        "calibration": {
            "cal_a": 2.0,
            "cal_b": -0.1,
            "log_clamp": [-4.0, 5.0],
        },
    }

    decoded = decode_depth(raw, manifest)

    expected = np.exp(
        2.0 * np.array([[[[-4.0, 5.0]]]], dtype=np.float32) - 0.1
    )
    np.testing.assert_allclose(decoded, expected, rtol=1e-6, atol=0.0)
