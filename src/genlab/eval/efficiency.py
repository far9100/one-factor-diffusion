# 效率統計：參數量、FLOPs（一次前向與 Phase 10 的訓練步）、NFE 與各項秒數（plan.md §4.7 第 5 項）。
"""品質不是唯一的比較維度——四個軸向的重點之一就是「這個技術要花多少計算換到那些品質」。

三個量必須分開看，因為它們會往不同方向走：

- **參數量**是模型的大小。DiT 依 §4.4 與 U-Net 配對到 ±10% 以內，所以軸向 D 的比較
  是「同樣大小、不同骨幹」。
- **每次前向的 FLOPs** 是模型的單次成本。潛空間模型（軸向 C）的參數量與基準幾乎相同，
  但因為在邊長四分之一的潛碼上跑（MNIST 是 7×7 對 28×28），每次前向在 MNIST 上只要 1/13.5。
- **NFE**（每張影像的網路呼叫次數）是取樣器的成本，與模型無關。DDIM 用 50 步取代
  祖先取樣的 1000 步，NFE 就少 20 倍。

每張影像的總成本是 FLOPs × NFE，這才是 F3「品質對計算」那張圖的橫軸。
只看其中任何一個都會得到錯的結論：軸向 C 每次前向便宜但仍要走 1000 步，
軸向 A 每次前向不變但步數少 20 倍。
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_gflops(forward: Callable[[], object]) -> float:
    """任意一次前向的 GFLOPs。

    `FlopCounterMode` 數的是乘加各算一次，所以 `Linear(in, out)` 在 batch 1 上是
    `2·in·out`——測試就拿這個當基準。§2.1 明列這個工具可用，不必自己數。
    """
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        forward()
    return counter.get_total_flops() / 1e9


class _GlobalOnlyTracker:
    """`FlopCounterMode` 的模組追蹤器的替身：只回報 "Global"，不在模組上掛任何 hook。

    `FlopCounterMode` 用 `torch.utils.module_tracker.ModuleTracker` 把計數分到各個模組，那個追蹤器在反向傳播上掛的 hook
    與「對葉節點呼叫 `torch.autograd.grad`」不相容（torch 2.11 直接丟 RuntimeError）——F0 的 R1 項正是這樣算的。
    總數只讀 "Global" 那一格，分到模組的細目這裡用不到，所以換掉追蹤器不改變總數。
    """

    parents = frozenset({"Global"})

    def __enter__(self) -> "_GlobalOnlyTracker":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def count_training_gflops(run: Callable[[], object]) -> float:
    """一段含反向傳播的計算（例如幾個訓練步）的 GFLOPs：Phase 10 的訓練 FLOPs（§4.7 第 5 項）。

    與 `count_gflops` 同一個計數慣例，差別只在不關梯度：`FlopCounterMode` 也數反向傳播裡的矩陣乘法與卷積。
    所以一層 `Linear` 的一步是前向的 2 倍（權重的梯度；輸入不需要梯度時不算輸入的梯度），疊兩層時再加上
    第二層輸入的梯度——深的網路因此趨近前向的 3 倍。優化器、EMA 與梯度裁剪是逐元素運算，不在計數裡，
    與 `gflops_forward` 不數 GroupNorm 與激活函數是同一條慣例。模組追蹤器換成 `_GlobalOnlyTracker`（R1 的
    `torch.autograd.grad` 與預設的追蹤器不相容），總數與 `FlopCounterMode` 用預設追蹤器算出的相同。
    """
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    counter.mod_tracker = _GlobalOnlyTracker()
    with counter:
        run()
    return counter.get_total_flops() / 1e9


def forward_gflops(model: nn.Module, shape: tuple[int, int, int]) -> float:
    """擴散網路對**單張**影像一次前向的 GFLOPs。

    batch 1 而不是實際批次：這樣得到的是「每張影像」的成本，可以直接乘以 NFE，
    也不會被批次大小的選擇污染。
    """
    model.eval()
    # 輸入建在模型所在的裝置上：模型在 GPU 而輸入在 CPU 會直接丟裝置不符的錯誤。
    device = next(model.parameters()).device
    x = torch.zeros(1, *shape, device=device)
    t = torch.zeros(1, dtype=torch.int64, device=device)
    y = torch.zeros(1, dtype=torch.int64, device=device)
    return count_gflops(lambda: model(x, t, y))


def efficiency_report(
    *,
    params: int,
    gflops_forward: float,
    nfe: int,
    train_seconds: float | None,
    gen_seconds: float,
    gen_seconds_per_image: float,
    params_ae: int | None = None,
    params_decoder: int | None = None,
    gflops_decoder: float | None = None,
    ae_train_seconds: float | None = None,
) -> dict:
    """組出 §4.8 的 `efficiency` 區塊。

    軸向 C 專用的四個欄位（`params_ae`、`params_decoder`、`gflops_decoder`、
    `ae_train_seconds`）在其他軸向是 None 而不是 0：0 會被讀成「量到了 0」，
    而實際上是「這個軸向沒有自編碼器」。主表的參數欄一律是擴散網路本身，
    自編碼器放在只有軸向 C 有值的鄰欄，這樣參數與時間的慣例才一致（§4.7 第 5 項）。
    """
    return {
        "params": int(params),
        "params_ae": params_ae,
        "params_decoder": params_decoder,
        "gflops_forward": float(gflops_forward),
        "gflops_decoder": gflops_decoder,
        "nfe": int(nfe),
        "train_seconds": train_seconds,
        "ae_train_seconds": ae_train_seconds,
        "gen_seconds": float(gen_seconds),
        "gen_seconds_per_image": float(gen_seconds_per_image),
    }


__all__ = ["count_gflops", "count_training_gflops", "efficiency_report", "forward_gflops", "parameter_count"]
