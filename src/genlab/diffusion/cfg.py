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


__all__ = ["ConditionalModel", "guided_prediction"]
