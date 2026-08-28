from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ultralytics.nn.modules.head import Depth

from tinymonodepth.stage_c import (
    BASELINE,
    SOURCE_COUNTS,
    STAGE_C_BATCH,
    STAGE_C_EPOCHS,
    RunConfig,
    depth_forward_lane,
    evaluate_five_epoch_gate,
    straight_through_clamp,
    source_code_identity,
    training_overrides,
    verify_forward_and_gradient_contract,
)


def _source_audit() -> dict:
    return {
        "splits": {
            "train": {"membership_sha256": "train-membership"},
            "val": {"membership_sha256": "val-membership"},
        }
    }


def _rows(epe: float, rmse: float) -> list[dict]:
    rows = []
    for epoch in range(STAGE_C_EPOCHS):
        rows.append(
            {
                "epoch": epoch,
                "image_count": SOURCE_COUNTS["val"],
                "epe_m": epe if epoch == STAGE_C_EPOCHS - 1 else BASELINE["epe_m"],
                "rmse_m": rmse if epoch == STAGE_C_EPOCHS - 1 else BASELINE["rmse_m"],
                "scale_ratio": 1.0,
                "coverage": 1.0,
                "pred_gt_8m_fraction": 0.0,
                "invalid_nonfinite_count": 0,
                "invalid_nonpositive_count": 0,
            }
        )
    return rows


def test_straight_through_clamp_preserves_values_and_replaces_gradient():
    official = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    official_output = official.clamp(-4.0, 5.0)
    official_output.sum().backward()
    candidate = torch.tensor([-5.0, 0.0, 6.0], requires_grad=True)
    candidate_output = straight_through_clamp(candidate)
    candidate_output.sum().backward()
    assert torch.equal(candidate_output, official_output)
    assert official.grad.tolist() == [0.0, 1.0, 0.0]
    assert candidate.grad.tolist() == [1.0, 1.0, 1.0]


def test_depth_forward_lane_is_bitwise_equal_and_restores_vendor_method():
    torch.manual_seed(1)
    head = Depth(c_mid=16, ch=(4, 8, 16)).eval()
    inputs = [
        torch.randn(1, 4, 8, 16),
        torch.randn(1, 8, 4, 8),
        torch.randn(1, 16, 2, 4),
    ]
    original = Depth.forward
    reference = head([value.clone() for value in inputs])
    with depth_forward_lane("clamp-ste") as contract:
        candidate = head([value.clone() for value in inputs])
        assert contract["patched"] is True
        assert Depth.forward is not original
    assert Depth.forward is original
    assert torch.equal(candidate, reference)


def test_loaded_head_forward_and_gradient_contract():
    head = Depth(c_mid=16, ch=(4, 8, 16))
    report = verify_forward_and_gradient_contract(head)
    assert report["comparisons"]["train"]["torch_equal"] is True
    assert report["comparisons"]["eval"]["torch_equal"] is True
    assert report["straight_through_gradient"] == [1.0, 1.0, 1.0]


def test_depth_forward_lane_restores_after_exception():
    original = Depth.forward
    with pytest.raises(RuntimeError, match="boom"):
        with depth_forward_lane("clamp-ste"):
            raise RuntimeError("boom")
    assert Depth.forward is original


def test_training_overrides_freeze_native_five_epoch_contract(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0",
        lane="clamp-ste",
        source_commit="a" * 40,
    )
    overrides = training_overrides(config, _source_audit())
    assert overrides["epochs"] == STAGE_C_EPOCHS
    assert overrides["batch"] == STAGE_C_BATCH
    assert overrides["nbs"] == STAGE_C_BATCH
    assert overrides["imgsz"] == 640
    assert overrides["rect"] is False
    assert overrides["augment"] is False
    assert overrides["amp"] is False
    assert overrides["save_period"] == 1
    assert overrides["_stage_c_lane"] == "clamp-ste"
    assert overrides["_stage_c_membership"] == {
        "train": "train-membership",
        "val": "val-membership",
    }


def test_training_overrides_reject_multi_device(tmp_path: Path):
    config = RunConfig(
        model=tmp_path / "model.pt",
        data=tmp_path / "data.yaml",
        output_dir=tmp_path / "run",
        device="0,1",
        lane="control",
        source_commit="a" * 40,
    )
    with pytest.raises(ValueError, match="forbids DDP"):
        training_overrides(config, _source_audit())


def test_five_epoch_gate_passes_only_both_improvement_thresholds():
    rows = _rows(BASELINE["epe_m"] * 0.89, BASELINE["rmse_m"] * 0.69)
    gate = evaluate_five_epoch_gate(rows)
    assert gate["passed"] is True
    assert all(gate["checks"].values())


def test_five_epoch_gate_fails_rmse_threshold():
    rows = _rows(BASELINE["epe_m"] * 0.89, BASELINE["rmse_m"] * 0.71)
    gate = evaluate_five_epoch_gate(rows)
    assert gate["passed"] is False
    assert gate["checks"]["raw_epe_improvement_ge_10pct"] is True
    assert gate["checks"]["raw_rmse_improvement_ge_30pct"] is False


def test_five_epoch_gate_rejects_missing_epoch():
    with pytest.raises(ValueError, match="epoch set drift"):
        evaluate_five_epoch_gate(_rows(1.0, 1.0)[:-1])


def test_source_code_identity_requires_full_lowercase_commit():
    with pytest.raises(ValueError, match="40-hex"):
        source_code_identity("7478a06")
