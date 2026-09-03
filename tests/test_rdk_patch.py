import copy

import torch

from tinymonodepth.rdk_patch import patch_model_for_rdk


def test_attention_patch_preserves_output():
    from ultralytics.nn.modules.block import Attention

    torch.manual_seed(0)
    original = Attention(32, num_heads=2).eval()
    patched = copy.deepcopy(original).eval()
    patch_model_for_rdk(patched)
    tensor = torch.randn(1, 32, 8, 8)
    with torch.no_grad():
        expected = original(tensor)
        actual = patched(tensor)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_area_attention_patch_preserves_output():
    from ultralytics.nn.modules.block import AAttn

    torch.manual_seed(0)
    original = AAttn(32, num_heads=2, area=1).eval()
    patched = copy.deepcopy(original).eval()
    patch_model_for_rdk(patched)
    tensor = torch.randn(1, 32, 8, 8)
    with torch.no_grad():
        expected = original(tensor)
        actual = patched(tensor)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
