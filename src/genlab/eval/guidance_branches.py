# DiT 的引導分支診斷：集合的清單、內積紀錄與判讀規則（plan.md §4.7 第 9 項 (c)、§4.8、§4.9 Phase 17）。
"""問題是：有引導時 DiT 比 U-Net 差得更多，差別在條件分支、無條件分支，還是引導向量本身？

引導後的預測是 `ε_u + w·(ε_c − ε_u)`，兩個分支來自同一個網路。這裡做兩件事。

**內積紀錄。** 六個網路（兩個骨幹 × 三個種子）各有條件與無條件兩個預測，共 12 個向量。在同一批輸入上記下它們兩兩的
平均內積（一個 12×12 的矩陣，每個輸入維度的平均）。任何兩個向量的差的大小都可以由它算出來：
‖a − b‖² = G[a,a] + G[b,b] − 2·G[a,b]。引導向量就是一個條件預測減一個無條件預測，所以同網路、同骨幹跨種子、跨骨幹
三種配對的引導向量大小，以及兩個骨幹的同一種分支差多少，都在這一個矩陣裡。

**分支交換。** `BranchSwap`（`diffusion/cfg.py`）讓條件分支與無條件分支來自兩個網路。交換後的預測等於「條件那一邊的
純模型」加上 (w − 1) 倍的無條件分歧，所以它天生比較像條件那一邊；而且兩個獨立訓練的網路的誤差不會互相抵消，
結果本來就可能變差，與骨幹無關。因此先做「同骨幹、不同種子」的對照，某個 w 的對照留在純模型附近，才做跨骨幹的交換。

這個模組不碰 GPU 也不讀檔：腳本（`scripts/dit_guidance.py`，決定哪些 w 可以跑跨骨幹的交換）與彙整
（`scripts/aggregate.py`，寫表）用的是同一份定義。門檻是 §4.9 的協定常數，只在這裡出現一次。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from genlab.matrix import TRAIN_SEEDS, format_knob_value, gen_seed, make_cell_id, tstr_seed

# 兩個骨幹與它們的模型名；取樣器與步數是 w 網格的協定取樣器（§4.9 Phase 12 第 1 點）。
BACKBONES = {"unet": "ddpm_unet_pixel", "dit": "ddpm_dit_pixel"}
SWAP_SAMPLER = "ddim"
SWAP_STEPS = 50
SWAP_WS = (2.0, 5.0)

# 內積紀錄的輸入：真實測試影像每類前 200 張、取樣軌跡每類 50 張，九個時間步。
REAL_IMAGES_PER_CLASS = 200
TRAJECTORY_IMAGES_PER_CLASS = 50
BRANCH_TIMESTEPS = tuple(range(100, 1000, 100))
BRANCHES = ("cond", "uncond")
NOISE_LABEL = "noise"

# 判讀的界線（§4.7 第 9 項 (c)）。
VALIDITY_BOUND = 1.0 / 3.0
UNCONDITIONAL_BOUNDS = (2.0 / 3.0, 1.0 / 3.0)  # X₁ 至少、X₂ 至多


def next_seed(seed: int, seeds: tuple[int, ...] = TRAIN_SEEDS) -> int:
    """配對用的「下一個種子」（mod 種子數）。只有一個種子時（冒煙）就是它自己。"""
    return seeds[(seeds.index(seed) + 1) % len(seeds)]


@dataclass(frozen=True)
class SwapSet:
    """一組分支交換：條件分支取自 `cond` 骨幹的 `cond_seed`，無條件分支取自 `uncond` 骨幹的 `uncond_seed`。"""

    cond: str
    cond_seed: int
    uncond: str
    uncond_seed: int
    w: float

    @property
    def kind(self) -> str:
        """`control`：兩個分支同骨幹（不同種子）；`cross`：跨骨幹。"""
        return "control" if self.cond == self.uncond else "cross"

    @property
    def set_id(self) -> str:
        return (f"swap_{self.cond}{self.cond_seed}_{self.uncond}{self.uncond_seed}"
                f"-{SWAP_SAMPLER}{SWAP_STEPS}-w{format_knob_value(self.w)}")

    @property
    def cond_model(self) -> str:
        return BACKBONES[self.cond]

    @property
    def uncond_model(self) -> str:
        return BACKBONES[self.uncond]

    @property
    def reference_cell(self) -> str:
        """條件網路自己的純格位：同一個取樣器、同一個 w、同一批初始雜訊。"""
        return make_cell_id(self.cond_model, SWAP_SAMPLER, SWAP_STEPS, self.w, self.cond_seed)

    @property
    def gen_seed(self) -> int:
        """初始雜訊用條件網路的 `gen_seed`，所以這一組與 `reference_cell` 逐張配對。"""
        return gen_seed(self.cond_model, self.cond_seed)

    @property
    def tstr_seed(self) -> int:
        return tstr_seed(self.set_id)

    @property
    def start(self) -> float:
        """λ 的起點：條件分支是 U-Net 時 0，是 DiT 時 1。"""
        return 0.0 if self.cond == "unet" else 1.0


def swap_sets(seeds: tuple[int, ...] = TRAIN_SEEDS, ws: tuple[float, ...] = SWAP_WS) -> list[SwapSet]:
    """全部的交換集合：先是對照（同骨幹跨種子），再是跨骨幹；各自依 w、骨幹、種子排。"""
    sets: list[SwapSet] = []
    for kind in ("control", "cross"):
        for w in ws:
            for cond in BACKBONES:
                uncond = cond if kind == "control" else next(name for name in BACKBONES if name != cond)
                for seed in seeds:
                    sets.append(SwapSet(cond, seed, uncond, next_seed(seed, seeds), w))
    return sets


def branch_labels(seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[str]:
    """內積矩陣的列與欄：`unet0:cond`、`unet0:uncond`、…、`dit2:uncond`，骨幹在外、種子居中、分支在內。"""
    return [f"{backbone}{seed}:{branch}" for backbone in BACKBONES for seed in seeds for branch in BRANCHES]


def nearest_timesteps(sequence: list[int], targets: tuple[int, ...] = BRANCH_TIMESTEPS) -> list[int]:
    """取樣器的時間步序列裡最接近每個目標的那一步（去掉重複，由大到小）。冒煙設定的 T 較小，目標會落在同一步上。"""
    chosen = {min(sequence, key=lambda step: (abs(step - target), step)) for target in targets}
    return sorted(chosen, reverse=True)


class GramAccumulator:
    """累計一組向量兩兩的內積：每個輸入維度的平均、對影像取平均。用 float64 累加。

    誤差之類的量是大數相減（預測本身的大小遠大於兩個預測的差），float32 累加幾千張之後差的那幾位數就不可靠了。
    """

    def __init__(self, labels: list[str]) -> None:
        self.labels = list(labels)
        self.total = torch.zeros(len(labels), len(labels), dtype=torch.float64)
        self.images = 0

    def add(self, vectors: list[Tensor]) -> None:
        """`vectors` 與 `labels` 同順序，每個是 (N, …) 的一批；全部在同一批輸入上算出來。"""
        if len(vectors) != len(self.labels):
            raise ValueError(f"要 {len(self.labels)} 個向量，收到 {len(vectors)} 個")
        stacked = torch.stack([v.reshape(v.shape[0], -1).to(torch.float64) for v in vectors])  # (k, N, D)
        self.total += torch.einsum("and,bnd->ab", stacked, stacked).cpu() / stacked.shape[-1]
        self.images += stacked.shape[1]

    def matrix(self) -> list[list[float]]:
        if self.images == 0:
            raise ValueError("還沒有累計任何影像")
        return (self.total / self.images).tolist()


def difference_power(gram: list[list[float]], labels: list[str], a: str, b: str) -> float:
    """‖a − b‖² 的每維平均：G[a,a] + G[b,b] − 2·G[a,b]。a 是條件、b 是無條件時就是那一對的引導向量大小。"""
    i, j = labels.index(a), labels.index(b)
    return gram[i][i] + gram[j][j] - 2.0 * gram[i][j]


def guidance_inner(gram: list[list[float]], labels: list[str], first: tuple[str, str], second: tuple[str, str]) -> float:
    """兩個引導向量 (c₁ − u₁) 與 (c₂ − u₂) 的內積（每維平均）。兩者相同時等於 `difference_power`。"""
    c1, u1, c2, u2 = (labels.index(name) for name in (*first, *second))
    return gram[c1][c2] - gram[c1][u2] - gram[u1][c2] + gram[u1][u2]


def leverage(w: float) -> float:
    """兩個分支差得一樣多時，換掉無條件分支會移動多少（以兩個純模型的差為單位）。

    引導後的預測是 w·ε_c − (w − 1)·ε_u：換掉無條件分支的份量是 w − 1，換掉條件分支的是 w，所以前者佔 (w − 1)/(2w − 1)。
    w = 2 是 1/3、w = 5 是 4/9：交換天生比較像條件那一邊，「條件分支」的判準因此不能以一半為界。
    """
    return (w - 1.0) / (2.0 * w - 1.0)


def placement(value: float, reference: float, mean_unet: float, mean_dit: float, start: float) -> float | None:
    """λ：這一組落在兩個純模型之間的哪裡（0 像純 U-Net，1 像純 DiT）。

    以條件網路自己的純格位 `reference` 為起點（同一批初始雜訊），離開起點的距離以兩個純模型的種子平均之差為單位。
    兩個純模型一樣時沒有單位可用，回 None。
    """
    gap = mean_dit - mean_unet
    if gap == 0.0:
        return None
    return start + (value - reference) / gap


def controls_valid(control_lambdas: dict[str, list[float]]) -> bool | None:
    """有效性：每個骨幹的對照，λ 的平均留在自己那一端的 1/3 以內。任何一個骨幹還沒有對照就是 None（未定）。

    不成立表示跨網路配對本身的代價已經與骨幹的差距同量級，那個 w 的跨骨幹交換不能判讀，也就不跑。
    """
    if set(control_lambdas) != set(BACKBONES) or not all(control_lambdas.values()):
        return None
    for backbone, values in control_lambdas.items():
        start = 0.0 if backbone == "unet" else 1.0
        if abs(sum(values) / len(values) - start) > VALIDITY_BOUND:
            return False
    return True


def attribution(x1: list[float], x2: list[float], w: float) -> str:
    """歸因。`x1`：條件 U-Net、無條件 DiT 的各組 λ；`x2`：條件 DiT、無條件 U-Net 的。

    - `unconditional`：X₁ ≥ 2/3 而且 X₂ ≤ 1/3——把 DiT 的無條件分支給 U-Net 就變得像 DiT，反過來就變得像 U-Net。
    - `conditional`：X₁ ≤ b/2 而且 X₂ ≥ 1 − b/2，b 是 `leverage(w)`——換掉無條件分支造成的移動不到「兩邊一樣」時的一半。
    - `inseparable`：其他情形，照數字報告。
    每個判定除了平均之外，還要求每一組配對都落在界線的同一側；`undetermined` 是還沒有數字。
    """
    if not x1 or not x2:
        return "undetermined"
    mean1, mean2 = sum(x1) / len(x1), sum(x2) / len(x2)
    high, low = UNCONDITIONAL_BOUNDS
    if mean1 >= high and mean2 <= low and all(v >= high for v in x1) and all(v <= low for v in x2):
        return "unconditional"
    half = leverage(w) / 2.0
    if mean1 <= half and mean2 >= 1.0 - half and all(v <= half for v in x1) and all(v >= 1.0 - half for v in x2):
        return "conditional"
    return "inseparable"


def pure_cell_id(backbone: str, seed: int, w: float) -> str:
    """一個骨幹、一個種子在 w 上的純格位（同一個取樣器與步數）。"""
    return make_cell_id(BACKBONES[backbone], SWAP_SAMPLER, SWAP_STEPS, w, seed)


def set_lambdas(sets: list[SwapSet], records: dict[str, dict], cells: dict[str, dict], value,
                seeds: tuple[int, ...] = TRAIN_SEEDS) -> dict[str, float]:
    """有紀錄的每一組的 λ。`records`：set_id → 交換紀錄；`cells`：cell_id → 格位 JSON；`value` 從兩者取同一個指標。

    兩個純模型在某個 w 的格位沒有齊、或兩者的平均相同，那個 w 的集合就沒有 λ。
    """
    lambdas: dict[str, float] = {}
    means: dict[float, dict[str, float] | None] = {}
    for item in sets:
        if item.w not in means:
            ids = {backbone: [pure_cell_id(backbone, seed, item.w) for seed in seeds] for backbone in BACKBONES}
            complete = all(cell_id in cells for group in ids.values() for cell_id in group)
            means[item.w] = (
                {backbone: sum(value(cells[i]) for i in group) / len(group) for backbone, group in ids.items()}
                if complete else None
            )
        pure = means[item.w]
        if pure is None or item.set_id not in records or item.reference_cell not in cells:
            continue
        placed = placement(value(records[item.set_id]), value(cells[item.reference_cell]), pure["unet"], pure["dit"], item.start)
        if placed is not None:
            lambdas[item.set_id] = placed
    return lambdas


def validity_by_w(sets: list[SwapSet], lambdas: dict[str, float]) -> dict[float, bool | None]:
    """每個 w 的有效性：那個 w 的對照全部有 λ 才判，否則是 None。"""
    result: dict[float, bool | None] = {}
    for w in sorted({item.w for item in sets}):
        controls = [item for item in sets if item.w == w and item.kind == "control"]
        if not controls or any(item.set_id not in lambdas for item in controls):
            result[w] = None
            continue
        by_backbone: dict[str, list[float]] = {}
        for item in controls:
            by_backbone.setdefault(item.cond, []).append(lambdas[item.set_id])
        result[w] = controls_valid(by_backbone)
    return result


__all__ = [
    "BACKBONES",
    "BRANCHES",
    "BRANCH_TIMESTEPS",
    "GramAccumulator",
    "NOISE_LABEL",
    "REAL_IMAGES_PER_CLASS",
    "SWAP_SAMPLER",
    "SWAP_STEPS",
    "SWAP_WS",
    "SwapSet",
    "TRAJECTORY_IMAGES_PER_CLASS",
    "UNCONDITIONAL_BOUNDS",
    "VALIDITY_BOUND",
    "attribution",
    "branch_labels",
    "controls_valid",
    "difference_power",
    "guidance_inner",
    "leverage",
    "nearest_timesteps",
    "next_seed",
    "placement",
    "pure_cell_id",
    "set_lambdas",
    "swap_sets",
    "validity_by_w",
]
