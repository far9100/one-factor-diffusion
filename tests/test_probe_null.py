# 閘門 G-F(iii) 的漂移統計量、GAN 探針的 null 分布與 `train_gan.py --gate` 的測試（plan.md §4.5、§5 Phase 8 任務 3；CHANGELOG 2026-09-14-20、-25）。
"""幾件事各釘一組已知答案：

- `fd_stability_statistics`：判定只看漂移量 B ≤ 0.10，門檻不隨 null 變；A、置換 p、null 的分位數只作資訊欄。
  在固定水準上來回抖、前後半均值相同的曲線 A 很大而 B 是 0，必須通過；單調下降必須不通過。
- `drift_permutation_p`：單調的視窗 p 是可能的最小值 2/252，常數視窗 p = 1。
- `FDProbe`：z 與標籤只抽一次、生成器在 eval 模式下跑（`fixed_noise` 不是口號）。
- `probe_null_statistics`：合成特徵上的 null 有正確的形狀與長度、同種子可重現、每一次重複都滿足 B ≤ A。
- `train_gan.py --gate`：不訓練，只讀既有摘要的 `fd_curve`，把探針欄位寫回同一份摘要。
"""

from __future__ import annotations

import json
import sys
import types

import pytest
import torch
from torch import nn

from genlab.baselines.gan import (
    FD_DRIFT_BASE_THRESHOLD,
    FD_STABILITY_WINDOW,
    PROBE_NULL_REPETITIONS,
    drift_permutation_p,
    fd_stability_statistics,
)
from genlab.config import gan2014_config, smoke_profile
from genlab.nn.classifier import Classifier
from genlab.training_gan import FDProbe
from genlab.utils import write_json
from conftest import load_script

NULL = {"statistic_a": {"median": 0.15, "q95": 0.30}, "statistic_b": {"median": 0.03, "q95": 0.06}}
FLAT = [80.0, 30.0, 12.0] + [5.0, 8.0, 8.0, 5.0, 5.0, 5.0, 8.0, 8.0, 5.0, 5.0]  # 後半 == 前半，A = 3/6.2
DRIFTING = [80.0, 30.0] + [20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0]  # 單調下降


def test_constants_are_the_protocol_values() -> None:
    assert FD_STABILITY_WINDOW == 10
    assert FD_DRIFT_BASE_THRESHOLD == 0.10
    assert PROBE_NULL_REPETITIONS == 200


def test_jitter_without_trend_passes_and_a_is_informational() -> None:
    out = fd_stability_statistics(FLAT, NULL)
    assert out["drift_b"] == pytest.approx(0.0, abs=1e-12)
    assert out["ratio_a"] == pytest.approx(3.0 / 6.2)
    assert out["ratio_a"] > 0.20, "這條曲線在舊規則下必須是不通過的，才測得到規則換了"
    assert out["passed"] is True
    assert out["decides"] == "drift_b" and "ratio_a" in out["informational"]
    assert out["window"] == FD_STABILITY_WINDOW and out["mean"] == pytest.approx(6.2)
    assert out["null_q95_a"] == 0.30 and out["null_median_b"] == 0.03


def test_monotone_drift_fails() -> None:
    out = fd_stability_statistics(DRIFTING, NULL)
    assert out["drift_b"] == pytest.approx(5.0 / 15.5)
    assert out["passed"] is False


def test_threshold_is_fixed_and_the_null_is_only_an_upper_bound() -> None:
    quiet = fd_stability_statistics(FLAT, NULL)
    loud = fd_stability_statistics(FLAT, {"statistic_b": {"median": 0.2, "q95": 0.4}})
    none = fd_stability_statistics(FLAT, None)
    for out in (quiet, loud, none):
        assert out["threshold_b"] == pytest.approx(FD_DRIFT_BASE_THRESHOLD)
        assert out["null_role"] == "upper_bound"
    assert quiet["null_available"] is True and none["null_available"] is False
    assert none["null_q95_b"] is None and none["null_q95_a"] is None
    # B 落在 0.10 與 1.5 × q95_B 之間的曲線：2026-09-14-20 的規則會放行，最後的裁決不放行
    window = [10.0] * 5 + [8.5] * 5
    out = fd_stability_statistics(window, {"statistic_b": {"median": 0.1, "q95": 0.2}})
    assert out["drift_b"] == pytest.approx(1.5 / 9.25) and out["passed"] is False


def test_permutation_p_known_answers() -> None:
    assert drift_permutation_p([10.0 - i for i in range(10)]) == pytest.approx(2 / 252)
    assert drift_permutation_p([7.0] * 10) == pytest.approx(1.0)
    assert drift_permutation_p(FLAT[-10:]) == pytest.approx(1.0)
    assert drift_permutation_p([0.0] * 10) is None
    assert fd_stability_statistics(DRIFTING, NULL)["drift_permutation_p"] == pytest.approx(2 / 252)


def test_short_or_empty_curve_is_undecided() -> None:
    assert fd_stability_statistics(None, NULL) is None
    assert fd_stability_statistics([], NULL) is None
    assert fd_stability_statistics([1.0] * (FD_STABILITY_WINDOW - 1), NULL) is None
    assert fd_stability_statistics([1.0] * FD_STABILITY_WINDOW, NULL)["passed"] is True


class _RecordingGenerator(nn.Module):
    """記下每次前向看到的 z、標籤與是否在訓練模式；輸出只依 z 而定。"""

    output_range = "signed"

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.seen: list[tuple[torch.Tensor, torch.Tensor, bool]] = []

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.seen.append((z.detach().clone(), labels.detach().clone(), self.training))
        return torch.tanh(self.scale * z.mean(dim=1)).view(-1, 1, 1, 1).expand(-1, 1, 28, 28)


def test_probe_draws_its_noise_once_and_runs_the_generator_in_eval_mode() -> None:
    profile = smoke_profile()
    judge = Classifier(profile.classifier).eval()
    real = types.SimpleNamespace(images=torch.rand(64, 1, 28, 28, generator=torch.Generator().manual_seed(0)) * 2 - 1)
    probe = FDProbe(judge, real, profile.gan, model_name="probe_test", train_seed=0, device="cpu", ridge=1e-6)
    generator = _RecordingGenerator().train()
    first, second = probe(generator), probe(generator)
    assert FDProbe.fixed_noise is True
    assert first == pytest.approx(second)
    calls = len(generator.seen) // 2
    assert calls >= 1
    for (z1, y1, training1), (z2, y2, training2) in zip(generator.seen[:calls], generator.seen[calls:]):
        assert torch.equal(z1, z2) and torch.equal(y1, y2)
        assert training1 is False and training2 is False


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
    """探針的參考值只取對應的虛無分布與地板（2,000 對 2,000 的地板不算）；探針欄位齊全，紀錄太短時穩定度欄位為 None。"""
    module = load_script("train_gan")
    assert module.probe_references(tmp_path) == (None, None)
    write_json(tmp_path / "metric_sanity.json", {"fd_floor": {"2000": {"mean": 5.5}}})
    assert module.probe_references(tmp_path) == (None, None), "2,000 對 2,000 的地板不是這個探針的地板"
    write_json(tmp_path / "probe_null.json", {**NULL, "fd_mean": 4.6, "fd_floor_2000_vs_2000": 6.0})
    null, floor = module.probe_references(tmp_path)
    assert null["statistic_b"]["q95"] == 0.06 and floor == 4.6

    fields = module.probe_fields(FLAT, smoke_profile().gan, null=null, floor=floor)
    assert set(fields) == {
        "fd_stability", "probe_fd_floor", "probe_fd_floor_definition", "probe_fd_last10_mean",
        "probe_uses_ema", "probe_fixed_noise",
    }
    assert fields["probe_fd_last10_mean"] == pytest.approx(6.2) and fields["probe_fd_floor"] == 4.6
    assert fields["probe_uses_ema"] is True and fields["probe_fixed_noise"] is True
    assert module.probe_fields(FLAT, gan2014_config(), null=null, floor=floor)["probe_uses_ema"] is False
    short = module.probe_fields([1.0, 2.0], smoke_profile().gan, null=null, floor=floor)
    assert short["fd_stability"] is None and short["probe_fd_last10_mean"] is None


def test_train_gan_gate_rewrites_the_summary_without_training(tmp_path, monkeypatch, capsys) -> None:
    module = load_script("train_gan")
    summary_path = tmp_path / "cgan_sn_pixel_s0.json"
    write_json(summary_path, {"model": "cgan_sn_pixel", "train_seed": 0, "fd_curve": FLAT, "steps": 18720})
    monkeypatch.setattr(module.registry, "train_summary_path", lambda name, seed: summary_path)
    monkeypatch.setattr(module, "probe_references", lambda: (NULL, 4.59))
    monkeypatch.setattr(sys, "argv", ["train_gan.py", "--model", "cgan_sn_pixel", "--train-seed", "0", "--gate"])
    assert module.main() == 0
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["steps"] == 18720, "--gate 只加欄位，不動原有的摘要"
    assert saved["fd_stability"]["passed"] is True and saved["fd_stability"]["drift_b"] == pytest.approx(0.0, abs=1e-12)
    assert saved["probe_fd_floor"] == 4.59 and saved["probe_fd_last10_mean"] == pytest.approx(6.2)
    assert saved["probe_uses_ema"] is True and saved["probe_fixed_noise"] is True
    out = capsys.readouterr().out
    assert "資訊欄，不判定" in out and "通過" in out

    write_json(summary_path, {"model": "cgan_sn_pixel", "train_seed": 0, "fd_curve": DRIFTING}, overwrite=True)
    assert module.main() == 1
    assert json.loads(summary_path.read_text(encoding="utf-8"))["fd_stability"]["passed"] is False
