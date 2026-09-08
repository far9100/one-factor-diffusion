# 記憶化檢查的測試（plan.md §4.7 第 4 項、§5 Phase 2 任務 2）。
"""這個指標最容易出現的失效是「看起來很合理但恆為真」。

τ_mem 若用同一批影像校準又量測，null rate 依定義就是 1.00%，不論距離的單位寫錯、
訓練與測試切反、還是尺度差了兩倍——測試與 sanity 數字都不會失敗。半分校準把這件事
變成可證偽的，所以這裡的測試也照著半分的假設寫。
"""

from __future__ import annotations

import pytest
import torch

from genlab.eval.memorization import (
    calibrate,
    distance_histogram,
    memorization_report,
    nearest_neighbour,
    to_unit_scale,
)


def _images(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, 28, 28, generator=g) * 2.0 - 1.0


# --------------------------------------------------------------------------------------
# 距離
# --------------------------------------------------------------------------------------


def test_to_unit_scale_maps_minus_one_one_to_zero_one() -> None:
    x = torch.tensor([[-1.0, 0.0, 1.0]]).reshape(1, 1, 1, 3)
    assert torch.allclose(to_unit_scale(x), torch.tensor([[0.0, 0.5, 1.0]]))


def test_exact_duplicates_have_distance_exactly_zero() -> None:
    """複製品必須報 0，不是 1e-2。

    篩選用的 ‖a‖²+‖b‖²−2a·b 展開式對相近的點會相消：實測用訓練影像自己當查詢，
    float32 回報到 1.8e-2、float64 到 3.1e-3。而「相近的點」正是這個指標唯一在乎的
    東西，所以選中的配對必須精確重算。這條測試就是那個重算的守門人。
    """
    train = to_unit_scale(_images(300, seed=0))
    query = train[:50].clone()
    distances, indices = nearest_neighbour(query, train)
    assert float(distances.max()) == 0.0
    assert torch.equal(indices.cpu(), torch.arange(50))


def test_nearest_neighbour_matches_a_brute_force_computation() -> None:
    train = to_unit_scale(_images(200, seed=1))
    query = to_unit_scale(_images(30, seed=2))
    distances, indices = nearest_neighbour(query, train, chunk_size=7)

    brute = torch.cdist(query.double(), train.double(), compute_mode="donot_use_mm_for_euclid_dist")
    assert torch.allclose(distances, brute.min(dim=1).values, atol=1e-9)
    assert torch.equal(indices.cpu(), brute.argmin(dim=1).cpu())


def test_chunking_does_not_change_the_result() -> None:
    train = to_unit_scale(_images(150, seed=3))
    query = to_unit_scale(_images(40, seed=4))
    a, _ = nearest_neighbour(query, train, chunk_size=1000)
    b, _ = nearest_neighbour(query, train, chunk_size=8)
    assert torch.allclose(a, b, atol=1e-12)


# --------------------------------------------------------------------------------------
# 直方圖
# --------------------------------------------------------------------------------------


def test_histogram_sums_to_the_number_of_images() -> None:
    d = torch.rand(500) * 10.0
    hist = distance_histogram(d, bins=64, hist_max=8.0)
    assert len(hist) == 64
    assert sum(hist) == 500


def test_histogram_puts_overflow_in_the_last_bin() -> None:
    # 8.0 是上界；15（純雜訊的量級）與 21（全白）都必須落進最後一個箱而不是消失。
    d = torch.tensor([0.0, 4.0, 8.0, 15.0, 21.0])
    hist = distance_histogram(d, bins=64, hist_max=8.0)
    assert sum(hist) == 5
    assert hist[0] == 1          # 0.0
    assert hist[-1] == 3         # 8.0、15.0、21.0 全都溢位到最後一箱


# --------------------------------------------------------------------------------------
# 校準與回報
# --------------------------------------------------------------------------------------


def test_calibration_and_measurement_use_disjoint_halves() -> None:
    """兩半必須互斥且合起來是全部，否則 null rate 不再可證偽。"""
    train = _images(100, seed=5)
    test = _images(60, seed=6)
    out = calibrate(test, train, percentile=1.0, split_fraction=0.5, seed=123, bins=64, hist_max=8.0)
    assert out["calibration_count"] == 30
    assert out["measurement_count"] == 30
    assert out["calibration_count"] + out["measurement_count"] == 60


def test_a_copy_of_the_training_set_is_flagged_completely() -> None:
    """生成集合就是訓練影像時，距離全為 0，rate 必須是 100%。"""
    train = _images(200, seed=7)
    report = memorization_report(train.clone(), train, tau=0.5, bins=64, hist_max=8.0)
    assert report["mem_rate"] == pytest.approx(1.0)
    assert report["min_dist"] == 0.0
    assert report["median_dist"] == 0.0
    assert report["hist"][0] == 200


def test_an_unrelated_set_is_not_flagged() -> None:
    train = _images(200, seed=8)
    other = _images(200, seed=9)
    report = memorization_report(other, train, tau=0.5, bins=64, hist_max=8.0)
    assert report["mem_rate"] == pytest.approx(0.0)
    assert report["min_dist"] > 0.5


def test_report_records_the_nearest_pairs_only_when_asked() -> None:
    train = _images(100, seed=10)
    gen = _images(40, seed=11)
    without = memorization_report(gen, train, tau=0.5, bins=64, hist_max=8.0)
    assert "nearest" not in without

    with_pairs = memorization_report(gen, train, tau=0.5, bins=64, hist_max=8.0, n_nearest=16)
    pairs = with_pairs["nearest"]
    assert len(pairs) == 16
    # 依距離遞增，且索引都在範圍內。
    assert pairs == sorted(pairs, key=lambda p: p[2])
    for gen_index, train_index, distance in pairs:
        assert 0 <= gen_index < 40 and 0 <= train_index < 100 and distance >= 0.0


def test_report_has_every_field_of_the_schema() -> None:
    train = _images(80, seed=12)
    gen = _images(30, seed=13)
    report = memorization_report(gen, train, tau=1.0, bins=64, hist_max=8.0, n_nearest=4)
    assert set(report) == {"tau", "mem_rate", "min_dist", "median_dist", "hist", "nearest"}
