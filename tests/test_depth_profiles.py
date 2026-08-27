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
        "calibration": calibration,
    }
    reconstructed = decode_depth(lowres_output, manifest)
    np.testing.assert_allclose(reconstructed, full_output, rtol=1e-5, atol=1e-5)
