# 記憶化檢查：生成影像與訓練集的像素距離（plan.md §4.7 第 4 項）。
"""生成模型有沒有只是把訓練影像背下來？

做法是對每張生成影像，找出它在訓練影像（MNIST 60,000 張、CIFAR-10 50,000 張）裡的最近鄰，量像素空間的 L2 距離
（[0, 1] 尺度）。距離特別小的就是「幾乎是複製品」。

門檻 τ_mem 不能憑感覺定，所以拿真實資料校準：真實測試影像對訓練集的距離，取第 1 百分位。
關鍵是**半分校準**——用測試集的一半定門檻、在另一半上量 null rate（§4.7 第 4 項）。
同一批影像既校準又量測的話，null 依定義恰好是 1.00%，那個數字與單元測試都不可能失敗，
就算距離的單位寫錯、或訓練與測試切分接反了也一樣。切成兩半之後「大約 1%」才變成
可以證偽的敘述，二項分布的 1σ 是 √(0.01·0.99/5000) = 0.14 pp。

**這個指標會被 guidance 混淆，報告時必須一起講**（§4.7）：CFG 的 w 越大，樣本越往
類別的典型樣貌收斂，而典型樣貌本來就坐在訓練集最密的地方。所以 §4.7 預期 `mem_rate` 隨 w 上升，
原因與「抄襲」無關（Phase 6 在 MNIST 上實測它只升到 w = 2–3、w ≥ 5 反而下降，見 Phase 6 的 CHANGELOG 條目）。
表格裡稱它為 train-set proximity rate 而不是記憶化率。
"""

from __future__ import annotations

import torch
from torch import Tensor


def to_unit_scale(images: Tensor) -> Tensor:
    """把 [-1, 1] 的影像攤平成 (N, D) 並映到 [0, 1]（§4.7 第 4 項的尺度）。

    尺度寫錯不會讓任何東西壞掉，只會讓 τ_mem 差一個常數倍——而由於門檻也是用同一段
    程式碼校準出來的，rate 甚至還會看起來很合理。這正是半分校準要防的那種錯。
    """
    return images.detach().flatten(1).add(1.0).div(2.0)


def nearest_neighbour(
    query: Tensor, reference: Tensor, *, chunk_size: int = 512
) -> tuple[Tensor, Tensor]:
    """每個 query 到 reference 的最近鄰距離與索引，兩者皆 (N,)。

    兩段式：先用 ‖a‖² + ‖b‖² − 2a·b 的展開式在 float32 上**篩選**出最近鄰的索引，
    再對選中的那一對**精確重算**距離。

    為什麼不能只靠展開式：它對相近的點會相消，而「相近的點」正是這個指標唯一關心的東西。
    實測用訓練影像自己當查詢（真實距離必定是 0），float32 的展開式回報到 **1.8e-2**、
    float64 到 3.1e-3，都不是 0；而對選中的配對精確重算得到 **0.0**。
    1.8e-2 相對於 τ_mem ≈ 1.26 是 1.5%，rate 不受影響，但 `min_dist` 會明顯失真——
    一個真的複製品應該報 0。

    為什麼篩選階段可以用 float32：那一步只需要 argmin。實測 200 個完全複製的查詢，
    argmin 全部正確指回自己。就算偶爾選到第二近的鄰居，回報的仍是一個真實存在的
    近鄰距離，對結論沒有影響。

    分塊是必要的：MNIST 的 10,000 × 60,000 float32 距離矩陣是 2.4 GB。
    """
    ref = reference.to(torch.float32)
    ref_sq = (ref * ref).sum(dim=1)

    distances: list[Tensor] = []
    indices: list[Tensor] = []
    for start in range(0, query.shape[0], chunk_size):
        chunk = query[start : start + chunk_size].to(torch.float32)
        d2 = ref_sq.unsqueeze(0) - 2.0 * chunk @ ref.T + (chunk * chunk).sum(dim=1, keepdim=True)
        best = d2.argmin(dim=1)
        # 精確重算選中的配對：float64、直接相減，不走展開式。
        exact = (chunk.double() - ref[best].double()).pow(2).sum(dim=1).sqrt()
        distances.append(exact)
        indices.append(best)

    return torch.cat(distances), torch.cat(indices)


def distance_histogram(distances: Tensor, bins: int, hist_max: float) -> list[int]:
    """固定分箱的計數；超過上界者落入最後一個箱（§4.8）。

    邊界固定在 config 裡且不再更動：換了邊界，跨格位的直方圖就不能再互相比較。
    """
    index = (distances / hist_max * bins).floor().long().clamp(0, bins - 1)
    return torch.bincount(index, minlength=bins).cpu().tolist()


def calibrate(
    test_images: Tensor,
    train_images: Tensor,
    *,
    percentile: float,
    split_fraction: float,
    seed: int,
    bins: int,
    hist_max: float | None,
    chunk_size: int = 512,
    distance_quantiles: tuple[float, ...] = (0.5, 0.99, 0.999),
) -> dict:
    """用真實測試影像校準 τ_mem，並在**另一半**上量 null rate。

    回傳 `tau`、`null_rate`、`null_hist`（量測那半的分布，供 F7 當背景）與兩半的大小，
    加上兩半合併的最近鄰距離分位數 `distance_quantiles`——Phase 11 訂 `mem_hist_max` 的規則讀它（plan.md §4.7 第 7 項）。
    `hist_max` 是 None（上界還沒依規則訂出來；CIFAR-10 的已在 Phase 11 訂為 16.0）時 `null_hist` 記 None：分箱還不存在，不能先用一個猜的上界分。
    """
    test = to_unit_scale(test_images)
    train = to_unit_scale(train_images)

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(test.shape[0], generator=generator).to(test.device)
    cut = int(round(test.shape[0] * split_fraction))
    calibration = test[order[:cut]]
    measurement = test[order[cut:]]

    cal_dist, _ = nearest_neighbour(calibration, train, chunk_size=chunk_size)
    tau = float(torch.quantile(cal_dist, percentile / 100.0))

    meas_dist, _ = nearest_neighbour(measurement, train, chunk_size=chunk_size)
    both = torch.cat([cal_dist, meas_dist]).to(torch.float64)
    return {
        "tau": tau,
        "percentile": percentile,
        "null_rate": float((meas_dist < tau).double().mean()),
        "null_hist": distance_histogram(meas_dist, bins, hist_max) if hist_max is not None else None,
        "calibration_count": int(calibration.shape[0]),
        "measurement_count": int(measurement.shape[0]),
        # 鍵是分位數本身的字串（"0.999"），規則直接用 `PilotConfig.mem_hist_quantile` 去查，不另寫一張對照表
        "distance_quantiles": {
            **{str(q): float(torch.quantile(both, q)) for q in distance_quantiles},
            "max": float(both.max()),
            "n": int(both.shape[0]),
        },
    }


def memorization_report(
    generated_images: Tensor,
    train_images: Tensor,
    *,
    tau: float,
    bins: int,
    hist_max: float,
    n_nearest: int = 0,
    chunk_size: int = 512,
) -> dict:
    """一個生成集合的 §4.8 `memorization` 區塊。

    `n_nearest > 0` 時額外記下最接近的幾對 `[gen_index, train_index, distance]`——
    只有 `w_main` 且 `train_seed = 0` 的格位需要（§4.7 第 4 項）。這裡只記索引，
    圖由 `figures.py` 畫（V12）：`evaluate.py` 記數字，不畫圖。
    """
    gen = to_unit_scale(generated_images)
    train = to_unit_scale(train_images)
    distances, indices = nearest_neighbour(gen, train, chunk_size=chunk_size)

    report = {
        "tau": tau,
        "mem_rate": float((distances < tau).double().mean()),
        "min_dist": float(distances.min()),
        "median_dist": float(distances.median()),
        "hist": distance_histogram(distances, bins, hist_max),
    }
    if n_nearest > 0:
        closest = distances.topk(min(n_nearest, distances.shape[0]), largest=False)
        report["nearest"] = [
            [int(g), int(indices[g]), float(distances[g])] for g in closest.indices.cpu()
        ]
    return report


__all__ = [
    "calibrate",
    "distance_histogram",
    "memorization_report",
    "nearest_neighbour",
    "to_unit_scale",
]
