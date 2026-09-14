# 閘門 G-F(iii) 的漂移統計量、GAN 探針的 null 分布與 `train_gan.py --gate` 的測試（plan.md §4.5、§5 Phase 8 任務 3；CHANGELOG 2026-09-14-20）。
"""三件事各釘一組已知答案：

- `fd_stability_statistics`：判定只看漂移量 B，A = (max − min)/mean 只作資訊欄——一條在地板上來回抖、
  但前後半均值相同的曲線 A 很大而 B 是 0，必須通過；一條單調下降的曲線 B 很大，必須不通過；門檻是
  max(0.10, 1.5 × q95_B)，沒有 null 時退到 0.10 並標明。
- `probe_null_statistics`：合成特徵上的 null 有正確的形狀與長度、同種子可重現、每一次重複都滿足 B ≤ A
  （|後半均值 − 前半均值| 不會超過 max − min）。
- `train_gan.py --gate`：不訓練，只讀既有摘要的 `fd_curve`，把四個探針欄位寫回同一份摘要。
"""

from __future__ import annotations

import json
import sys

import pytest
import torch

from genlab.baselines.gan import (
    FD_DRIFT_BASE_THRESHOLD,
    FD_DRIFT_NULL_FACTOR,
    FD_STABILITY_WINDOW,
    PROBE_NULL_REPETITIONS,
    fd_stability_statistics,
)
from genlab.config import gan2014_config, smoke_profile
from genlab.utils import write_json
from conftest import load_script

NULL = {"statistic_a": {"median": 0.15, "q95": 0.30}, "statistic_b": {"median": 0.03, "q95": 0.06}}
FLAT = [80.0, 30.0, 12.0] + [5.0, 8.0, 8.0, 5.0, 5.0, 5.0, 8.0, 8.0, 5.0, 5.0]  # 後半 == 前半，A = 3/6.2
DRIFTING = [80.0, 30.0] + [20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0]  # 單調下降


def test_constants_are_the_protocol_values() -> None:
    assert FD_STABILITY_WINDOW == 10
    assert FD_DRIFT_BASE_THRESHOLD == 0.10
    assert FD_DRIFT_NULL_FACTOR == 1.5
    assert PROBE_NULL_REPETITIONS == 200


def test_jitter_on_the_floor_passes_and_a_is_informational() -> None:
    out = fd_stability_statistics(FLAT, NULL)
    assert out["drift_b"] == pytest.approx(0.0, abs=1e-12)
    assert out["ratio_a"] == pytest.approx(3.0 / 6.2)
    assert out["ratio_a"] > 0.20, "這條曲線在舊規則下必須是不通過的，才測得到規則換了"
    assert out["passed"] is True
    assert out["decides"] == "drift_b" and out["informational"] == ["ratio_a"]
    assert out["window"] == FD_STABILITY_WINDOW and out["mean"] == pytest.approx(6.2)
    assert out["null_q95_a"] == 0.30 and out["null_median_b"] == 0.03


def test_monotone_drift_fails() -> None:
    out = fd_stability_statistics(DRIFTING, NULL)
    assert out["drift_b"] == pytest.approx(5.0 / 15.5)
    assert out["passed"] is False


def test_threshold_is_the_larger_of_base_and_null() -> None:
    low = fd_stability_statistics(FLAT, NULL)
    assert low["threshold_b"] == pytest.approx(FD_DRIFT_BASE_THRESHOLD) and low["null_available"] is True
    loud = fd_stability_statistics(FLAT, {"statistic_b": {"median": 0.05, "q95": 0.08}})
    assert loud["threshold_b"] == pytest.approx(0.12)
    none = fd_stability_statistics(FLAT, None)
    assert none["threshold_b"] == pytest.approx(FD_DRIFT_BASE_THRESHOLD) and none["null_available"] is False
    assert none["null_q95_b"] is None and none["null_q95_a"] is None


def test_short_or_empty_curve_is_undecided() -> None:
    assert fd_stability_statistics(None, NULL) is None
    assert fd_stability_statistics([], NULL) is None
    assert fd_stability_statistics([1.0] * (FD_STABILITY_WINDOW - 1), NULL) is None
    assert fd_stability_statistics([1.0] * FD_STABILITY_WINDOW, NULL)["passed"] is True


def _null(seed: int, repetitions: int = 12) -> dict:
    reference_module = load_script("reference")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    reference = torch.randn(3000, 16, generator=generator)
    pool = torch.randn(5000, 16, generator=generator)
    return reference_module.probe_null_statistics(
        reference, pool, n_probe=400, sequence_length=FD_STABILITY_WINDOW, repetitions=repetitions,
        ridge=1e-6, generator=torch.Generator(device="cpu").manual_seed(seed + 1),
    )


def test_probe_null_has_the_declared_shape_and_b_never_exceeds_a() -> None:
    out = _null(0)
    assert out["n_probe"] == 400 and out["sequence_length"] == FD_STABILITY_WINDOW and out["repetitions"] == 12
    assert len(out["statistic_a"]["values"]) == 12 and len(out["statistic_b"]["values"]) == 12
    assert out["fd_mean"] > 0 and out["fd_std"] >= 0
    for a, b in zip(out["statistic_a"]["values"], out["statistic_b"]["values"]):
        assert 0 <= b <= a + 1e-12
    for key in ("statistic_a", "statistic_b"):
        assert out[key]["median"] <= out[key]["q95"]
        assert min(out[key]["values"]) <= out[key]["median"] <= max(out[key]["values"])


def test_probe_null_is_reproducible_from_its_seed() -> None:
    first, second = _null(3, repetitions=4), _null(3, repetitions=4)
    assert first["statistic_b"]["values"] == second["statistic_b"]["values"]
    assert first["fd_mean"] == second["fd_mean"]


def test_probe_fields_and_references(tmp_path) -> None:
    module = load_script("train_gan")
    assert module.probe_references(tmp_path) == (None, None)
    write_json(tmp_path / "metric_sanity.json", {"fd_floor": {"2000": {"mean": 5.5}}})
    assert module.probe_references(tmp_path) == (None, 5.5)
    write_json(tmp_path / "probe_null.json", {**NULL, "fd_floor_2000_vs_2000": 6.0})
    null, floor = module.probe_references(tmp_path)
    assert null["statistic_b"]["q95"] == 0.06 and floor == 6.0

    fields = module.probe_fields(FLAT, smoke_profile().gan, null=null, floor=floor)
    assert set(fields) == {"fd_stability", "probe_fd_floor", "probe_fd_last10_mean", "probe_uses_ema"}
    assert fields["probe_fd_last10_mean"] == pytest.approx(6.2) and fields["probe_fd_floor"] == 6.0
    assert fields["probe_uses_ema"] is True
    assert module.probe_fields(FLAT, gan2014_config(), null=null, floor=floor)["probe_uses_ema"] is False
    short = module.probe_fields([1.0, 2.0], smoke_profile().gan, null=null, floor=floor)
    assert short["fd_stability"] is None and short["probe_fd_last10_mean"] is None


def test_train_gan_gate_rewrites_the_summary_without_training(tmp_path, monkeypatch, capsys) -> None:
    module = load_script("train_gan")
    summary_path = tmp_path / "cgan_sn_pixel_s0.json"
    write_json(summary_path, {"model": "cgan_sn_pixel", "train_seed": 0, "fd_curve": FLAT, "steps": 18720})
    monkeypatch.setattr(module.registry, "train_summary_path", lambda name, seed: summary_path)
    monkeypatch.setattr(module, "probe_references", lambda: (NULL, 5.99))
    monkeypatch.setattr(sys, "argv", ["train_gan.py", "--model", "cgan_sn_pixel", "--train-seed", "0", "--gate"])
    assert module.main() == 0
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["steps"] == 18720, "--gate 只加欄位，不動原有的摘要"
    assert saved["fd_stability"]["passed"] is True and saved["fd_stability"]["drift_b"] == pytest.approx(0.0, abs=1e-12)
    assert saved["probe_fd_floor"] == 5.99 and saved["probe_fd_last10_mean"] == pytest.approx(6.2)
    assert saved["probe_uses_ema"] is True
    out = capsys.readouterr().out
    assert "資訊欄，不判定" in out and "通過" in out

    write_json(summary_path, {"model": "cgan_sn_pixel", "train_seed": 0, "fd_curve": DRIFTING}, overwrite=True)
    assert module.main() == 1
    assert json.loads(summary_path.read_text(encoding="utf-8"))["fd_stability"]["passed"] is False
