# Classifier-free guidance：條件與無條件預測的組合。全部取樣器共用這一個實作。
"""一個 guidance 實作服務所有取樣器（plan.md §9 第 2 條）。

想法：訓練時以機率 p_uncond 把標籤換成 null token，於是同一組權重同時學會了
條件模型 ε(x, t, y) 與無條件模型 ε(x, t, ∅)。取樣時把兩者外插：

    guided = out_u + w · (out_c − out_u)

w = 1 時化簡成 out_c，也就是純條件生成；w = 0 得到 out_u，純無條件。
w > 1 把預測往「更像這個類別」的方向推得比模型本身更遠——樣本更清晰、
更容易辨識，但多樣性下降。這個取捨就是 §6 要掃 w 的原因。

注意這裡的慣例：w = 1 表示不加 guidance，對應 CFG 原文的 w_paper = 0（w = 1 + w_paper）。
整份專案一律用這個慣例（§4.2）。

被 guide 的量對 DDPM／DDIM 是 ε，對 Flow Matching 是速度 v；組合方式相同，
所以同一個函式兩邊都能用。
"""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor


class ConditionalModel(Protocol):
    """取樣器對模型的唯一要求。"""

    null_label_index: int

    def __call__(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor: ...


def guided_prediction(model: ConditionalModel, x: Tensor, t: Tensor, y: Tensor, w: float) -> Tensor:
    """回傳經 guidance 組合後的預測。

    w = 1 時只做一次條件前向：組合會化簡成 out_c，多算的那次無條件前向不影響結果。
    這正是 §4.6 的 NFE 公式 `steps × (2 if w ≠ 1 else 1)` 的來源。

    其他 w 則把條件與無條件的輸入沿 batch 維串接後**一次**前向。分兩次呼叫在數學上
    等價，但一次前向能讓 GPU 保持滿載，而且避免兩次呼叫之間任何隨機狀態的差異。
    """
    if w == 1.0:
        return model(x, t, y)

    n = x.shape[0]
    null = torch.full_like(y, model.null_label_index)

    x_both = torch.cat([x, x], dim=0)
    t_both = torch.cat([t, t], dim=0)
    y_both = torch.cat([y, null], dim=0)

    out = model(x_both, t_both, y_both)
    out_c, out_u = out[:n], out[n:]
    return out_u + w * (out_c - out_u)


class BranchSwap:
    """條件分支與無條件分支來自兩個網路的「模型」（plan.md §4.2、§4.7 第 9 項，Phase 17 的診斷）。

    它滿足 `ConditionalModel`：標籤是 null token 的列交給 `uncond_model`，其餘的列交給 `cond_model`。
    `guided_prediction` 與每一個取樣器因此一行都不用改——它們只是照常把條件與無條件串成一批、呼叫一次模型。
    這是診斷用的構造，不是一個模型：它不進矩陣，也沒有自己的權重。兩個引數是同一個網路時，結果就是那個網路。

    每個網路只看到屬於它的那幾列（不是整批算完再挑），所以兩個網路各做一半的前向，總量與一個網路相同。
    """

    def __init__(self, cond_model: ConditionalModel, uncond_model: ConditionalModel) -> None:
        if cond_model.null_label_index != uncond_model.null_label_index:
            raise ValueError("兩個網路的 null token 索引不同，不能互換分支")
        self.cond_model = cond_model
        self.uncond_model = uncond_model
        self.null_label_index = cond_model.null_label_index

    def __call__(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
        null = y == self.null_label_index
        if not bool(null.any()):
            return self.cond_model(x, t, y)
        if bool(null.all()):
            return self.uncond_model(x, t, y)
        out = torch.empty_like(x)
        out[~null] = self.cond_model(x[~null], t[~null], y[~null]).to(out.dtype)
        out[null] = self.uncond_model(x[null], t[null], y[null]).to(out.dtype)
        return out


def drop_labels(
    labels: Tensor, p_uncond: float, null_index: int, generator: torch.Generator | None = None
) -> Tensor:
    """訓練端的 CFG：以機率 p_uncond 逐樣本獨立把標籤換成 null token（§4.2）。

    逐樣本獨立（而非整批一起換）很重要：整批換的話，同一個 batch 內的梯度全部來自
    條件或全部來自無條件，兩種模式的更新就被人為地分開了。四個模型的訓練都走這裡，
    像素與潛空間的損失函式只是各自呼叫它；用的是訓練迴圈的 generator，所以丟棄也由
    訓練種子決定（§2.3 第 3 條）。p_uncond = 0 時仍抽一次亂數：這正是訓練那 12 個
    網路時的程式所做的，generator 的消耗因此逐位元相同，網路才能從種子重現。
    """
    mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p_uncond
    return torch.where(mask, torch.full_like(labels, null_index), labels)


__all__ = ["BranchSwap", "ConditionalModel", "drop_labels", "guided_prediction"]
