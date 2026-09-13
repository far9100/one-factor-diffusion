# FD 與 PRDC 的測試（plan.md §4.7 第 3 項、§5 Phase 2 任務 2）。
"""這兩個指標的錯誤不會讓任何東西壞掉，只會讓結論反過來。

FD 少了一項、PRDC 把自己算進最近鄰——程式照樣跑完、數字照樣落在合理範圍，
而「哪個技術比較好」的答案就換了一個。所以這裡每一條都拿封閉解或已知答案比對，
而不是只檢查「有沒有回傳四個介於 0 和 1 的數」。
"""

from __future__ import annotations

import pytest
import torch

from genlab.eval.feature_metrics import (
    feature_stats,
    frechet_distance,
    knn_radius,
    prdc,
    prdc_per_class,
)


# --------------------------------------------------------------------------------------
# Fréchet 距離
# --------------------------------------------------------------------------------------


def test_fd_of_identical_statistics_is_zero() -> None:
    torch.manual_seed(0)
    x = torch.randn(200, 16)
    mu, sigma = feature_stats(x)
    assert frechet_distance(mu, sigma, mu, sigma) == pytest.approx(0.0, abs=1e-8)


def test_fd_between_diagonal_gaussians_matches_the_closed_form() -> None:
    """對角共變異時 FD 有封閉解：‖μ1−μ2‖² + Σ(σ1,i − σ2,i)²。

    這是唯一能逐位元釘住整條計算路徑（平方根、夾心、跡）的測試。
    夾心若寫成非對稱的 Σ1 Σ2，特徵值會變複數；少了 tr(Σ1)+tr(Σ2) 那兩項，
    數字仍然是正的、仍然隨分布差距單調上升，只是不再是 FD。
    """
    torch.manual_seed(0)
    d = 12
    mu1 = torch.randn(d, dtype=torch.float64)
    mu2 = torch.randn(d, dtype=torch.float64)
    s1 = torch.rand(d, dtype=torch.float64) + 0.5
    s2 = torch.rand(d, dtype=torch.float64) + 0.5

    sigma1 = torch.diag(s1**2)
    sigma2 = torch.diag(s2**2)

    expected = float(((mu1 - mu2) ** 2).sum() + ((s1 - s2) ** 2).sum())
    assert frechet_distance(mu1, sigma1, mu2, sigma2) == pytest.approx(expected, rel=1e-6)


def test_fd_is_symmetric_in_its_two_arguments() -> None:
    torch.manual_seed(1)
    a, b = torch.randn(300, 8), torch.randn(300, 8) * 1.7 + 0.4
    mu_a, sig_a = feature_stats(a)
    mu_b, sig_b = feature_stats(b)
    forward = frechet_distance(mu_a, sig_a, mu_b, sig_b)
    backward = frechet_distance(mu_b, sig_b, mu_a, sig_a)
    assert forward == pytest.approx(backward, rel=1e-8)


def test_fd_survives_a_rank_deficient_covariance() -> None:
    """smoke 模式的 100 個樣本在 256 維裡最多張出 99 維，其餘特徵值理論上就是 0。

    浮點誤差會讓它們變成 -1e-13 這種數，沒有夾到 0 的話開根號直接得到 NaN——
    而 smoke 測試本來就會走到這條路徑。
    """
    torch.manual_seed(2)
    x = torch.randn(20, 64)  # 20 個樣本、64 維：必然秩虧
    mu, sigma = feature_stats(x)
    value = frechet_distance(mu, sigma, mu, sigma)
    assert value == value, "FD 是 NaN，代表秩虧的共變異沒有被夾到 0"
    assert value == pytest.approx(0.0, abs=1e-8)


def test_feature_stats_adds_the_ridge_and_uses_float64() -> None:
    torch.manual_seed(3)
    x = torch.randn(50, 6)
    mu, sigma = feature_stats(x, ridge=1e-3)
    assert mu.dtype == torch.float64 and sigma.dtype == torch.float64
    _, sigma0 = feature_stats(x, ridge=0.0)
    assert torch.allclose(sigma - sigma0, 1e-3 * torch.eye(6, dtype=torch.float64))


# --------------------------------------------------------------------------------------
# PRDC
# --------------------------------------------------------------------------------------


def test_knn_radius_excludes_the_point_itself() -> None:
    # 等距一維點：0, 1, 2, 3, 4。
    x = torch.arange(5, dtype=torch.float64).reshape(-1, 1)
    radius = knn_radius(x, k=2)
    # 端點 0：其他點的距離是 1, 2, 3, 4，第 2 近的是 2。
    assert float(radius[0]) == pytest.approx(2.0)
    # 中點 2：兩側各有一個距離 1、一個距離 2，第 2 近的是 1。
    assert float(radius[2]) == pytest.approx(1.0)
    # 把自己算進去的話，端點的第 2 近會變成 1（自己 0、鄰居 1），整排都小一號。
    assert float(radius[0]) != pytest.approx(1.0)


def test_prdc_of_identical_sets_is_exactly_one_and_density_is_1_2() -> None:
    """相同集合必須給 precision = recall = coverage = 1，density 恰為 (k+1)/k = 1.2。

    density 的 1.2 是整個 PRDC 實作唯一的硬性數值指紋：把自己算進最近鄰會得到 1.0，
    差 20%，而且那個偏移不會跨格位抵銷。這條測試就是為了釘死它。
    """
    torch.manual_seed(0)
    x = torch.randn(120, 8)
    out = prdc(x, x, k=5)
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] == pytest.approx(1.0)
    assert out["coverage"] == pytest.approx(1.0)
    assert out["density"] == pytest.approx(6 / 5)


@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_identical_sets_give_density_k_plus_one_over_k_for_any_k(k: int) -> None:
    torch.manual_seed(1)
    x = torch.randn(80, 5)
    assert prdc(x, x, k=k)["density"] == pytest.approx((k + 1) / k)


def test_a_shrunken_set_raises_precision_and_lowers_coverage_and_recall() -> None:
    """模式崩潰的特徵：樣本都擠在中央，個個「像真的」，但涵蓋不到真實分布的外圍。

    與平移分開測：兩種缺陷同時出現時 precision 一升一降會抵銷，
    任何指標的正負號都釘不住，測試就變成只在檢查「有回傳數字」。
    """
    torch.manual_seed(0)
    real = torch.randn(400, 4)
    baseline = prdc(torch.randn(400, 4), real, k=5)
    shrunk = prdc(torch.randn(400, 4) * 0.25, real, k=5)

    assert shrunk["precision"] > baseline["precision"]
    assert shrunk["coverage"] < baseline["coverage"]
    assert shrunk["recall"] < baseline["recall"]


def test_a_shifted_set_lowers_precision() -> None:
    """整體平移：樣本離開了真實資料的支撐集，保真度必須下降。"""
    torch.manual_seed(0)
    real = torch.randn(400, 4)
    baseline = prdc(torch.randn(400, 4), real, k=5)
    shifted = prdc(torch.randn(400, 4) + 3.0, real, k=5)

    assert shifted["precision"] < baseline["precision"]
    assert shifted["density"] < baseline["density"]


def test_prdc_per_class_averages_without_weighting() -> None:
    """頂層四個數是十類的未加權平均，且逐類值一併記下（§4.7 第 3 項）。"""
    torch.manual_seed(0)
    gen = torch.randn(300, 4)
    real = torch.randn(300, 4)
    gen_labels = torch.arange(10).repeat_interleave(30)
    # 真實側刻意做成不等量，模擬真實測試集每類 892–1135 張的情形。
    real_labels = torch.cat([torch.full((25 + c,), c, dtype=torch.int64) for c in range(10)])
    real = real[: real_labels.shape[0]]

    out = prdc_per_class(gen, gen_labels, real, real_labels, k=5)
    assert out["k"] == 5
    for name in ("precision", "recall", "density", "coverage"):
        assert len(out["per_class"][name]) == 10
        assert out[name] == pytest.approx(sum(out["per_class"][name]) / 10)


def test_prdc_rejects_k_not_smaller_than_the_set() -> None:
    x = torch.randn(4, 3)
    with pytest.raises(ValueError):
        knn_radius(x, k=4)


def test_prdc_per_class_records_zeros_for_a_class_with_too_few_generated_samples() -> None:
    """無條件格位以 judge 的預測分類時，某一類可能整類缺席（§4.7 第 3 項）。

    那一類的四個值記 0：沒有樣本就沒有真實球被蓋到，也沒有樣本落進真實球；
    其餘九類照常算，頂層平均仍是十類的未加權平均。
    """
    torch.manual_seed(0)
    gen = torch.randn(270, 4)
    real = torch.randn(300, 4)
    gen_labels = torch.arange(1, 10).repeat_interleave(30)  # 類別 0 一張都沒有
    real_labels = torch.arange(10).repeat_interleave(30)

    out = prdc_per_class(gen, gen_labels, real, real_labels, k=5)
    for name in ("precision", "recall", "density", "coverage"):
        assert out["per_class"][name][0] == 0.0
        assert len(out["per_class"][name]) == 10
        assert out[name] == pytest.approx(sum(out["per_class"][name]) / 10)
    # 只有 3 張（≤ k）也走同一條路
    few = prdc_per_class(gen[:3], torch.zeros(3, dtype=torch.int64), real, real_labels, k=5)
    assert few["per_class"]["coverage"][0] == 0.0
