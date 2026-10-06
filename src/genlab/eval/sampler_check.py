# 新取樣器的實作檢核（plan.md §4.9 的 Phase 18 段）：格位開跑之前，三條針對「低雜訊端留下雜訊」這類缺陷的判準。
"""Phase 17 的 Heun 取樣器在終點多做一次校正，把雜訊留在樣本裡。它通過了「步數夠多時與一階取樣器收斂到同一個解」的檢查，
因為那個檢查只看誤差有多大，不看誤差長什麼樣子。這裡的三條判準看的是樣子，每一條都拿同一批初始雜訊下的參考解來比：

1. **相鄰像素差的均方根不高於參考解的 1.02 倍。** 殘留的雜訊是高頻的；欠積分的樣本偏模糊（比值小於 1），留下雜訊的偏銳利。
2. **與參考解的差裡，初始雜訊的係數不高於 +0.01。** 把（樣本 − 參考解）對初始雜訊做最小平方，係數是正的就表示有一份初始雜訊沒有被拿掉。
3. **二階取樣器的誤差低於同一組格點、同樣呼叫次數的一階取樣器。** 二階若沒有比一階準，那一半多出來的呼叫就沒有發揮作用。

參考解是 `ddimmid` 的 100 步。任何一條不過，那個取樣器的格位就不跑（§4.9）。這些判準是針對缺陷訂的，不是「與原型的數字相同」。

這個模組不碰 GPU、不讀檔：要檢的情形由矩陣的格位推出來，量測是三個純函式；取樣與紀錄在 `scripts/sampler_check.py`。
"""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor

from genlab.matrix import Cell

# 被檢的取樣器（都在基準的權重上）與它們的模型
MODEL = "ddpm_unet_pixel"
CHECKED_SAMPLERS = ("ddimmid", "ddimflow", "midflow")
# 二階取樣器 → 同一組格點上的一階取樣器；N 步的二階與 2N 步的一階呼叫次數相同
FIRST_ORDER = {"ddimmid": "ddim", "midflow": "ddimflow"}
REFERENCE_SAMPLER = "ddimmid"
REFERENCE_STEPS = 100
# 判準的界線與影像數（§4.9 的協定常數）
NEIGHBOUR_BOUND = 1.02
NOISE_BOUND = 0.01
IMAGES_PER_CLASS = 25
TRAIN_SEED = 0
SEED_KEY = "phase18|sampler_check"


class Case(NamedTuple):
    """要檢的一個情形：取樣器、步數、引導權重。"""

    sampler: str
    steps: int
    w: float

    @property
    def name(self) -> str:
        return f"{self.sampler}{self.steps}-w{self.w:g}"


def cases(cells: list[Cell], ws: tuple[float, ...]) -> list[Case]:
    """「這些格位用到的每一個步數、兩個 w」：三個取樣器在矩陣裡出現過的步數，各配上每一個 w。

    w = 1 的格位只有 NFE 最少的那個步數，但缺陷與 w 無關——哪個步數出問題，在兩個 w 上都要看得到，所以不照格位逐格對。
    """
    out: list[Case] = []
    for sampler in CHECKED_SAMPLERS:
        steps = sorted({cell.steps for cell in cells if (cell.model, cell.sampler) == (MODEL, sampler)})
        out += [Case(sampler, count, float(w)) for count in steps for w in ws]
    return out


def partner(case: Case) -> Case | None:
    """同一組格點、同樣呼叫次數的一階取樣器；一階的取樣器沒有。"""
    first_order = FIRST_ORDER.get(case.sampler)
    return None if first_order is None else Case(first_order, 2 * case.steps, case.w)


def reference(w: float, steps: int = REFERENCE_STEPS) -> Case:
    return Case(REFERENCE_SAMPLER, steps, float(w))


def neighbour_rms(images: Tensor) -> float:
    """相鄰像素差的均方根（橫向與縱向的每一對合在一起算）：樣本的高頻能量。"""
    dx = (images[..., :, 1:] - images[..., :, :-1]).double()
    dy = (images[..., 1:, :] - images[..., :-1, :]).double()
    return float(((dx.pow(2).sum() + dy.pow(2).sum()) / (dx.numel() + dy.numel())).sqrt())


def noise_coefficient(images: Tensor, solution: Tensor, noise: Tensor) -> float:
    """（樣本 − 參考解）對初始雜訊的最小平方係數。正的表示樣本裡留著一份初始雜訊。"""
    difference = (images - solution).double().flatten()
    start = noise.double().flatten()
    return float((difference @ start) / (start @ start))


def rms_difference(images: Tensor, solution: Tensor) -> float:
    """樣本與參考解之間的均方根差：軌跡的誤差。"""
    return float((images - solution).double().pow(2).mean().sqrt())


def verdict(neighbour: float, reference_neighbour: float, coefficient: float, error: float, partner_error: float | None) -> dict:
    """三條判準各自過不過。一階的取樣器沒有第三條（`order` 是 None）；`passed` 是有的那幾條都過。"""
    checks = {
        "neighbour": neighbour <= NEIGHBOUR_BOUND * reference_neighbour,
        "noise": coefficient <= NOISE_BOUND,
        "order": None if partner_error is None else error < partner_error,
    }
    return {**checks, "passed": all(value for value in checks.values() if value is not None)}


__all__ = [
    "CHECKED_SAMPLERS",
    "Case",
    "FIRST_ORDER",
    "IMAGES_PER_CLASS",
    "MODEL",
    "NEIGHBOUR_BOUND",
    "NOISE_BOUND",
    "REFERENCE_SAMPLER",
    "REFERENCE_STEPS",
    "SEED_KEY",
    "TRAIN_SEED",
    "cases",
    "neighbour_rms",
    "noise_coefficient",
    "partner",
    "reference",
    "rms_difference",
    "verdict",
]
