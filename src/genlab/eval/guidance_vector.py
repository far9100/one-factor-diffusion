# 引導向量的診斷：集合的清單、量尺、判讀規則與類別掃描的分解（plan.md §4.7 第 10 項 (c)、§4.8、§4.9 Phase 18）。
"""問題是：同樣的 w，引導把 DiT 的樣本推得比 U-Net 遠。這個差別是誰帶著的、在取樣的哪一段產生、落在引導向量的哪個成分？

Phase 17 的分支交換（`eval/guidance_branches.py`）把條件分支與無條件分支換成兩個網路。它的引導向量是一個網路的條件預測減
另一個網路的無條件預測，在代數上等於「後者自己的引導向量，減去兩個網路條件預測的差」——那個差有沒有作用，交換分不出來。
這裡的三樣東西各拿掉一個變因：

**移植。** `diffusion.cfg.GuidanceTransplant`：條件預測來自網路 a，引導向量整個來自網路 b。引導向量是 b 自己的兩個分支之差，
兩個網路之間共同的偏移不在裡面。

**時間窗。** 同一個包裝、a 與 b 是同一個網路，只在取樣的前半或後半開引導。沒有任何跨網路的東西。

**類別掃描。** 不取樣：在同一批狀態上讓每個網路算十個類別的條件預測與一個無條件預測，把無條件預測投影到類別預測的仿射包。

**量尺。** 兩個生成集合在 judge 特徵空間裡的 Fréchet 距離是**平方距離**：落在兩個集合正中間的第三個集合，到兩邊都是四分之一，
不是一半。所以這裡比的都是它的平方根，或由三個 FD 用餘弦定理算出來的位置。把 FD 當成線性距離來讀，
會把「沿著軸走到了另一端」讀成「跑到別處」（CHANGELOG 2026-10-06-12）。

這個模組不碰 GPU 也不讀檔：腳本（`scripts/dit_guidance.py`，決定跨骨幹的移植能不能跑）與彙整（`scripts/aggregate.py`，寫表）
用的是同一份定義。界線是 §4.9 的協定常數，只在這裡出現一次。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from genlab.eval.guidance_branches import BACKBONES, BRANCH_TIMESTEPS, SWAP_SAMPLER, SWAP_STEPS, next_seed
from genlab.matrix import TRAIN_SEEDS, format_knob_value, gen_seed, make_cell_id, tstr_seed
from genlab.utils import T_975

# 取樣器與步數沿用分支交換的（w 網格的協定取樣器，DDIM-50）；w 是 `w_main`，由呼叫端從 profile 給。
SAMPLER = SWAP_SAMPLER
STEPS = SWAP_STEPS
# 時間窗：取樣序列的前一半（高雜訊）與後一半（低雜訊）。
WINDOWS = ("first", "last")
# 判讀的界線（§4.7 第 10 項 (c)）。
ON_AXIS_BOUND = 0.25          # 離軸量（平方、以軸長的平方為單位）不超過它才算「在軸上」：離軸的距離不到軸長的一半
LOW_BOUND, HIGH_BOUND = 1.0 / 3.0, 2.0 / 3.0
# 類別掃描的輸入：真實測試影像每類前 100 張、取樣軌跡每類 50 張，九個時間步（與 Phase 17 的分支紀錄相同的時間步）。
SWEEP_REAL_PER_CLASS = 100
SWEEP_TRAJECTORY_PER_CLASS = 50
SWEEP_TIMESTEPS = BRANCH_TIMESTEPS
# 仿射投影裡，類別預測之差的 Gram 矩陣有兩道門檻，過了兩道的特徵值才算一個方向；有效的方向少於「類別數 − 1」時不報後驗權重。
# 相對的：小於最大特徵值的這個比例就當成零。絕對的：一個方向的長度不到預測本身長度的 `PROJECTION_NOISE` 倍也當成零——
# 網路的輸出是 float32（相對精度約 1e-7），類別預測之差小到那個量級就只是捨入。只有相對的那一道時，
# 十個預測完全相同的極限會把捨入誤差裡最大的那一個當成方向。
PROJECTION_RCOND = 1e-6
PROJECTION_NOISE = 1e-6
BAND_NAMES = ("mean", "coarse", "medium", "fine")


# --------------------------------------------------------------------------------------
# 集合
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GuidedSet:
    """一組矩陣外的集合：條件預測來自 `base` 骨幹的 `base_seed`，引導向量來自 `guide` 骨幹的 `guide_seed`。

    `kind`：`control`（移植，兩者同骨幹、不同種子）、`cross`（移植，跨骨幹）、`window`（同一個網路，只在 `window` 那一段引導）。
    """

    kind: str
    base: str
    base_seed: int
    guide: str
    guide_seed: int
    w: float
    window: str | None = None

    @property
    def set_id(self) -> str:
        tail = f"-{SAMPLER}{STEPS}-w{format_knob_value(self.w)}"
        if self.kind == "window":
            return f"window_{self.base}{self.base_seed}_{self.window}{tail}"
        return f"transplant_{self.base}{self.base_seed}_{self.guide}{self.guide_seed}{tail}"

    @property
    def base_model(self) -> str:
        return BACKBONES[self.base]

    @property
    def guide_model(self) -> str:
        return BACKBONES[self.guide]

    @property
    def reference_cell(self) -> str:
        """條件網路自己在同一個 w 的純格位：引導軸的終點（位置 1），與這一組同一批初始雜訊。"""
        return make_cell_id(self.base_model, SAMPLER, STEPS, self.w, self.base_seed)

    @property
    def origin_cell(self) -> str:
        """條件網路自己在 w = 1 的格位：引導軸的起點（位置 0），被推動的距離由它量起。"""
        return make_cell_id(self.base_model, SAMPLER, STEPS, 1.0, self.base_seed)

    @property
    def gen_seed(self) -> int:
        return gen_seed(self.base_model, self.base_seed)

    @property
    def tstr_seed(self) -> int:
        return tstr_seed(self.set_id)


def transplant_sets(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[GuidedSet]:
    """移植的集合：先是每個骨幹一組對照（第一個種子配下一個種子），再是跨骨幹的（兩個方向、每個種子一組）。"""
    sets = [GuidedSet("control", backbone, seeds[0], backbone, next_seed(seeds[0], seeds), w) for backbone in BACKBONES]
    for base in BACKBONES:
        guide = next(name for name in BACKBONES if name != base)
        sets += [GuidedSet("cross", base, seed, guide, next_seed(seed, seeds), w) for seed in seeds]
    return sets


def window_sets(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[GuidedSet]:
    """時間窗的集合：每個骨幹、每個窗、每個種子一組；條件與引導是同一個網路。"""
    return [GuidedSet("window", backbone, seed, backbone, seed, w, window)
            for backbone in BACKBONES for window in WINDOWS for seed in seeds]


def pure_cell_ids(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> dict[str, list[str]]:
    """每個骨幹在 w 上的純格位（同一個取樣器與步數），依種子排。"""
    return {backbone: [make_cell_id(model, SAMPLER, STEPS, w, seed) for seed in seeds] for backbone, model in BACKBONES.items()}


def window_timesteps(sequence: list[int], window: str) -> frozenset[int]:
    """時間窗涵蓋的時間步：`first` 是取樣序列的前一半（步數是奇數時多的那一步歸後半），`last` 是其餘的。"""
    if window not in WINDOWS:
        raise ValueError(f"未知的時間窗 {window!r}；可用的是 {WINDOWS}")
    half = len(sequence) // 2
    return frozenset(sequence[:half] if window == "first" else sequence[half:])


# --------------------------------------------------------------------------------------
# 量尺
# --------------------------------------------------------------------------------------


def distance(fd: float) -> float:
    """兩個集合之間的距離：FD 的平方根。有限樣本下 FD 可能是極小的負數，夾到 0。"""
    return max(float(fd), 0.0) ** 0.5


def axis_position(fd_set_origin: float, fd_set_end: float, fd_origin_end: float) -> tuple[float, float]:
    """一組在引導軸上的位置與離軸量，由三個 FD 用餘弦定理算。

    軸由起點 O（位置 0）到終點 A（位置 1）。位置 τ = ½ + (FD(S, O) − FD(S, A)) / (2·FD(O, A))：把 S 投影到那條線上。
    離軸量 = (FD(S, O) − τ²·FD(O, A)) / FD(O, A)：垂直於軸的平方距離，以軸長的平方為單位。
    正中間的集合是 (0.5, 0)，不是「到兩邊都很近」。
    """
    if fd_origin_end <= 0.0:
        raise ValueError("軸的兩端是同一個集合，沒有軸可言")
    position = 0.5 + (fd_set_origin - fd_set_end) / (2.0 * fd_origin_end)
    return position, (fd_set_origin - position * position * fd_origin_end) / fd_origin_end


def on_axis(off_axis: float) -> bool:
    return off_axis <= ON_AXIS_BOUND


def rulers(fd_set_origin: float, fd_set_end: float, fd_origin_end: float) -> dict:
    """一組的量尺紀錄：三個 FD、被推動的距離、軸上的位置、離軸量。"""
    position, off_axis = axis_position(fd_set_origin, fd_set_end, fd_origin_end)
    return {"fd_origin": fd_set_origin, "fd_reference": fd_set_end, "fd_axis": fd_origin_end,
            "displacement": distance(fd_set_origin), "position": position, "off_axis": off_axis}


def fd_between(record: dict, first: str, second: str) -> float:
    """距離紀錄（`distances/{name}.json`）裡兩個集合之間的 FD。紀錄是集合的 id 加一個對稱的矩陣。"""
    index = {name: position for position, name in enumerate(record["sets"])}
    return float(record["fd"][index[first]][index[second]])


def pure_displacements(record: dict, w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> dict[str, list[float]]:
    """每個骨幹、每個種子的純格位在 w 上被推動的距離：√FD(那個網路 w = 1 的格位, 它在 w 的格位)。"""
    origin, end = pure_cell_ids(1.0, seeds), pure_cell_ids(w, seeds)
    return {backbone: [distance(fd_between(record, o, a)) for o, a in zip(origin[backbone], end[backbone])]
            for backbone in BACKBONES}


def displacement_reference(displacements: dict[str, list[float]]) -> dict:
    """兩個純模型被推動的距離 D_U、D_D，與移植、時間窗的前提（§4.7 第 10 項 (c)）。

    前提：D_D − D_U 超過 t(0.975, 自由度) · s · √(2/n)，s 是兩個骨幹的位移合併的標準差（三個種子時自由度 4、√(2/3)）。
    φ 與 ψ 都以這個差當單位；差分不出來，它們就沒有意義。不到兩個種子時沒有標準差，`holds` 是 None（未定）。
    """
    unet, dit = displacements["unet"], displacements["dit"]
    d_unet, d_dit = sum(unet) / len(unet), sum(dit) / len(dit)
    dof = (len(unet) - 1) + (len(dit) - 1)
    out = {"d_unet": d_unet, "d_dit": d_dit, "gap": d_dit - d_unet, "pooled_std": None, "dof": dof, "threshold": None, "holds": None}
    if len(unet) < 2 or len(unet) != len(dit):
        return out
    squares = sum((v - d_unet) ** 2 for v in unet) + sum((v - d_dit) ** 2 for v in dit)
    pooled = (squares / dof) ** 0.5
    critical = T_975.get(dof, T_975[max(k for k in T_975 if k <= dof)])
    threshold = critical * pooled * (2.0 / len(unet)) ** 0.5
    out.update(pooled_std=pooled, threshold=threshold, holds=out["gap"] > threshold)
    return out


def pixel_statistics(images: Tensor) -> dict[str, float]:
    """一個影像集合的三個像素統計：每張影像平均亮度在影像之間的標準差、每張影像內像素標準差的平均、相鄰像素差的均方根。

    輸入是 `Split.images`（[-1, 1] 的 float，由 uint8 還原）；數字換到 [0, 1] 的尺度。它們說一組「怎麼不一樣」——
    亮度的離散、對比、高頻——不進任何判讀。
    """
    if not images.is_floating_point():
        raise TypeError(f"像素統計要 [-1, 1] 的浮點影像（`Split.images`），收到 {images.dtype}")
    x = (images.to(torch.float64) + 1.0) / 2.0
    flat = x.flatten(1)
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return {
        "brightness_dispersion": float(flat.mean(1).std()),
        "contrast": float(flat.std(1).mean()),
        # 橫向與縱向的每一對相鄰像素合在一起算一個均方根（不是兩個方向的均方相加）
        "neighbour_rms": float(((dx.pow(2).sum() + dy.pow(2).sum()) / (dx.numel() + dy.numel())).sqrt()),
    }


# --------------------------------------------------------------------------------------
# 判讀（§4.7 第 10 項 (c)）
# --------------------------------------------------------------------------------------


def transplant_score(displacement: float, d_unet: float, d_dit: float, base: str) -> float | None:
    """φ：0 是「被推動的距離與條件網路自己的一樣」，1 是「與引導向量來源的骨幹一樣」。兩個純模型一樣時沒有單位，回 None。"""
    gap = d_dit - d_unet
    if gap == 0.0:
        return None
    return (displacement - d_unet) / gap if base == "unet" else (d_dit - displacement) / gap


def control_valid(score: float | None, off_axis: float) -> bool:
    """一組對照通過：在軸上，而且 |φ| ≤ 1/3——條件預測與引導向量來自不同種子，本身沒有把樣本推到別處。"""
    return score is not None and on_axis(off_axis) and abs(score) <= LOW_BOUND


def transplant_validity(controls: dict[str, tuple[float | None, float]]) -> bool | None:
    """有效性：每個骨幹都有一組對照，而且都通過。對照還沒齊是 None（未定）。`controls`：骨幹 → (φ, 離軸量)。"""
    if set(controls) != set(BACKBONES):
        return None
    return all(control_valid(score, off_axis) for score, off_axis in controls.values())


def transplant_attribution(cross: list[tuple[float | None, float]]) -> str:
    """歸因。`cross`：每一組跨骨幹移植的 (φ, 離軸量)。

    - `guidance_vector`：全部在軸上而且 φ ≥ 2/3——被推動的距離跟著引導向量的來源走。
    - `conditional`：全部在軸上而且 φ ≤ 1/3——跟著條件預測的來源走。
    - `between`：其他情形（介於兩者，或有集合離軸），照數字報告。`undetermined`：還沒有數字。
    """
    if not cross or any(score is None for score, _ in cross):
        return "undetermined"
    if not all(on_axis(off_axis) for _, off_axis in cross):
        return "between"
    if all(score >= HIGH_BOUND for score, _ in cross):
        return "guidance_vector"
    if all(score <= LOW_BOUND for score, _ in cross):
        return "conditional"
    return "between"


def window_score(excess: float, full_excess: float) -> float | None:
    """ψ：這個窗下 DiT 比 U-Net 多被推動的量，除以全程引導時多出來的量。"""
    return None if full_excess == 0.0 else excess / full_excess


def window_outcome(first: float | None, last: float | None) -> str:
    """時間窗的結局，由 ψ_前 與 ψ_後 決定。

    `high_noise`：只開前半（高雜訊）就夠；`low_noise`：只開後半就夠；`either`：任一段都夠；`both`：兩段都要；
    `inseparable`：其他情形。
    """
    if first is None or last is None:
        return "undetermined"
    if first >= HIGH_BOUND and last >= HIGH_BOUND:
        return "either"
    if first <= LOW_BOUND and last <= LOW_BOUND:
        return "both"
    if first >= HIGH_BOUND and last <= LOW_BOUND:
        return "high_noise"
    if last >= HIGH_BOUND and first <= LOW_BOUND:
        return "low_noise"
    return "inseparable"


def mostly_off_axis(off_axis_values: list[float]) -> bool:
    """超過一半的集合離軸：量尺的前提不成立，φ 與 ψ 的標籤不套用，只報數字。"""
    return bool(off_axis_values) and sum(1 for value in off_axis_values if not on_axis(value)) * 2 > len(off_axis_values)


# --------------------------------------------------------------------------------------
# 類別掃描：仿射投影與頻段
# --------------------------------------------------------------------------------------


class AffineHull(NamedTuple):
    """一批影像各自的類別仿射包（`affine_hull` 的結果）。

    `centre`（N, 1, D）是十個類別預測的平均，`contrasts`（N, K, D）是每個類別預測減它；`solver`（N, K, K）把
    「`contrasts` 與（目標 − 中心）的內積」變成最小範數的係數，只用留下來的方向；`rank`（N,）是留下來的方向數。
    """

    centre: Tensor
    contrasts: Tensor
    solver: Tensor
    rank: Tensor


def affine_hull(class_predictions: Tensor) -> AffineHull:
    """由類別預測 (K, N, D) 建每張影像的仿射包。分解只做一次，之後可以投影任意多個目標。

    類別預測之差的 Gram 矩陣（K × K）做特徵分解，過了兩道門檻（`PROJECTION_RCOND`、`PROJECTION_NOISE`）的特徵值才算一個方向。
    K × K 的分解在 CPU 上做：一批幾百個 10 × 10 的矩陣，搬過去的成本可以忽略，而且不依賴 GPU 的批次特徵分解。
    """
    classes = class_predictions.to(torch.float64).permute(1, 0, 2)            # (N, K, D)
    centre = classes.mean(dim=1, keepdim=True)                                 # (N, 1, D)
    contrasts = classes - centre                                               # (N, K, D)，每個樣本的 K 個向量和為零
    gram = contrasts @ contrasts.transpose(1, 2)                               # (N, K, K)
    values, vectors = torch.linalg.eigh(gram.cpu())
    floor = PROJECTION_NOISE**2 * classes.pow(2).sum(dim=2).mean(dim=1, keepdim=True).cpu()   # (N, 1)：預測長度平方的平均
    keep = (values > PROJECTION_RCOND * values[:, -1:]) & (values > floor)
    inverse = torch.where(keep, 1.0 / values.clamp_min(1e-300), torch.zeros_like(values))
    solver = (vectors * inverse.unsqueeze(1)) @ vectors.transpose(1, 2)        # 只在留下來的方向上的擬反矩陣
    return AffineHull(centre, contrasts, solver.to(classes.device), keep.sum(dim=1).to(classes.device))


def project_on_hull(hull: AffineHull, target: Tensor) -> tuple[Tensor, Tensor]:
    """把 `target`（N, D）投影到仿射包上，回傳 (包上的點 (N, D)、權重 (N, K)，和為 1)。

    只沿留下來的方向投影：被丟掉的方向上，點留在仿射包的中心。所以這是一個正交投影——對同一個包投影兩個目標再相減，
    就是它們的差落在那些方向上的部分。
    """
    offset = target.to(torch.float64).unsqueeze(1) - hull.centre               # (N, 1, D)
    coefficients = hull.solver @ (hull.contrasts @ offset.transpose(1, 2))     # 最小範數解，(N, K, 1)
    point = hull.centre.squeeze(1) + (coefficients.transpose(1, 2) @ hull.contrasts).squeeze(1)
    weights = coefficients.squeeze(2)
    # 最小範數解的 K 個係數和本來就是零；再減一次平均只是把捨入誤差拿掉，讓權重的和恰好是 1
    weights = 1.0 / hull.contrasts.shape[1] + weights - weights.mean(dim=1, keepdim=True)
    return point, weights


def affine_projection(class_predictions: Tensor, unconditional: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """把無條件預測投影到類別預測的仿射包（權重和為 1）。

    `class_predictions`：(K, N, D)；`unconditional`：(N, D)；都用 float64。回傳 (包內的點 (N, D)、權重 (N, K)、有效方向數 (N,))。
    理想的模型裡，無條件預測就是類別預測依後驗機率的加權平均，權重是那個狀態的類別後驗；所以包內的部分是「類別的資訊」，
    包外的部分與任何兩個類別之差都正交。類別預測幾乎相同時（高雜訊端）權重定不出來——投影本身仍然穩定，
    只是特徵值太小的方向被丟掉，回傳的有效方向數會小於 K − 1。
    """
    hull = affine_hull(class_predictions)
    point, weights = project_on_hull(hull, unconditional)
    return point, weights, hull.rank


def band_powers(vectors: Tensor, shape: tuple[int, int, int]) -> Tensor:
    """把一批向量依空間頻率分成四段，回傳每段的能量（每維平均），(N, 4)，四段相加等於整個向量的能量。

    四段是巢狀的區塊平均：每個通道的整張平均、把影像切成 4 × 4 格的區塊平均減掉它、切成 16 × 16 格的區塊平均減掉前一層、剩下的。
    每一層都是前一層所在子空間裡的投影，所以四段互相正交。主資料集的 32 × 32 是 8 × 8 與 2 × 2 的區塊。
    邊長不能被 16 整除時沒有中間那一層可切（MNIST 的 28 × 28 只切得出 7 × 7 的區塊）：「中」就是區塊平均以下的全部，「細」是零。
    """
    channels, height, width = shape
    x = vectors.reshape(vectors.shape[0], channels, height, width).to(torch.float64)

    def block_mean(kernel: int) -> Tensor:
        if kernel <= 1:
            return x
        pooled = F.avg_pool2d(x, kernel)
        return pooled.repeat_interleave(kernel, dim=2).repeat_interleave(kernel, dim=3)

    coarse_kernel = max(height // 4, 1)
    medium_kernel = max(height // 16, 1)
    if height != width or height % coarse_kernel or height % medium_kernel or coarse_kernel % medium_kernel:
        raise ValueError(f"頻段分解要方形、邊長能被區塊整除的影像，收到 {height}×{width}")
    levels = [x.mean(dim=(2, 3), keepdim=True).expand_as(x), block_mean(coarse_kernel), block_mean(medium_kernel), x]
    parts = [levels[0]] + [levels[i] - levels[i - 1] for i in range(1, 4)]
    return torch.stack([part.pow(2).flatten(1).mean(dim=1) for part in parts], dim=1)


def plane_power(vector: Tensor, first: Tensor, second: Tensor) -> Tensor:
    """`vector` 落在 `first` 與 `second` 張成的平面上的能量（每維平均），(N,)。

    用在引導向量對「狀態本身與條件預測」的平面：那是增益型的成分——把預測整個放大或縮小、或往狀態的方向推——
    理想的引導向量在這個平面上的分量幾乎是零。
    """
    v, a, b = (t.to(torch.float64).flatten(1) for t in (vector, first, second))
    a_unit = a / a.norm(dim=1, keepdim=True).clamp_min(1e-300)
    b_rest = b - (b * a_unit).sum(dim=1, keepdim=True) * a_unit
    b_unit = b_rest / b_rest.norm(dim=1, keepdim=True).clamp_min(1e-300)
    along = (v * a_unit).sum(dim=1).pow(2) + (v * b_unit).sum(dim=1).pow(2)
    return along / v.shape[1]


# 每個網路一個數的統計（對影像取平均）；能量都是每個輸入維度的平均。
SWEEP_ENERGIES = ("guidance", "inside", "outside", "between_class", "plane")
SWEEP_PARTS = ("guidance", "inside", "outside")


class SweepAccumulator:
    """一個時間步上、幾個網路的類別掃描統計：每個網路的純量與跨網路的內積矩陣，全部用 float64 累加。

    對每個網路、每張影像，引導向量 g = 自己那一類的條件預測 − 無條件預測，拆成兩份：

    - 包內 `inside`：g 落在「類別預測之差」張成的那些方向上的部分——類別之間的差張得出來的那一份；
    - 包外 `outside`：其餘的，與那些方向都正交。

    兩份是同一個正交投影的兩半，所以 `guidance` = `inside` + `outside`，能量恰好相加；這是唯一當成分解來讀的一組。
    十個類別預測張得滿 K − 1 個方向時，自己那一類的條件預測本來就在仿射包上，包內就等於「條件預測 − 無條件預測在包上的投影」。
    有方向因為太小被丟掉時（`full_rank` 小於 1 的地方），那個方向上的分量歸在包外。各個頻段**不**相加：
    正交是對整個向量說的，一個頻段裡兩份之間可以有交叉項。

    跨網路的內積矩陣回答「這一份在兩個種子之間重現多少」：兩個種子的內積是共同的那一份，自己的能量減掉它是種子自己的。
    `weight_true` 是仿射權重裡落在影像自己那一類的那一個（理想模型下是那個狀態的類別後驗），只在十個類別預測張得滿
    K − 1 個方向的影像上取平均；`full_rank` 是那些影像的比例，不是 1 的地方權重就不該讀。
    """

    def __init__(self, networks: list[str], shape: tuple[int, int, int]) -> None:
        self.networks = list(networks)
        self.shape = shape
        count = len(networks)
        self.energies = {name: torch.zeros(count, dtype=torch.float64) for name in SWEEP_ENERGIES}
        self.bands = {name: torch.zeros(count, len(BAND_NAMES), dtype=torch.float64) for name in SWEEP_PARTS}
        self.grams = {name: torch.zeros(count, count, dtype=torch.float64) for name in SWEEP_PARTS}
        self.weight_sum = torch.zeros(count, dtype=torch.float64)
        self.full_rank = torch.zeros(count, dtype=torch.float64)
        self.images = 0

    def add(self, state: Tensor, labels: Tensor, class_predictions: list[Tensor], unconditional: list[Tensor]) -> None:
        """`class_predictions[i]`：第 i 個網路的 (K, N, …)；`unconditional[i]`：(N, …)。全部在同一批狀態 `state` 上算出來。"""
        if len(class_predictions) != len(self.networks) or len(unconditional) != len(self.networks):
            raise ValueError(f"要 {len(self.networks)} 個網路的預測，收到 {len(class_predictions)} 與 {len(unconditional)}")
        n = state.shape[0]
        flat_state = state.reshape(n, -1).to(torch.float64)
        index = labels.reshape(-1).long()
        rows = torch.arange(n, device=state.device)
        parts: dict[str, list[Tensor]] = {name: [] for name in SWEEP_PARTS}
        for i, (classes, uncond) in enumerate(zip(class_predictions, unconditional)):
            classes = classes.reshape(classes.shape[0], n, -1).to(torch.float64)
            uncond = uncond.reshape(n, -1).to(torch.float64)
            hull = affine_hull(classes)
            uncond_point, weights = project_on_hull(hull, uncond)
            rank = hull.rank
            own = classes[index, rows]                                              # 每張影像自己那一類的條件預測
            guidance = own - uncond
            # 兩個點投影到同一個包上再相減：引導向量落在留下來的類別方向上的部分
            inside = project_on_hull(hull, own)[0] - uncond_point
            vectors = {"guidance": guidance, "inside": inside, "outside": guidance - inside}
            dims = own.shape[1]
            energies = {name: vector.pow(2).sum(1) / dims for name, vector in vectors.items()}
            energies["between_class"] = (classes - classes.mean(dim=0)).pow(2).sum(2).mean(0) / dims
            energies["plane"] = plane_power(vectors["guidance"], flat_state, own)
            for name, values in energies.items():
                self.energies[name][i] += float(values.sum())
            determined = rank == classes.shape[0] - 1
            self.weight_sum[i] += float(weights[rows, index][determined].sum())
            self.full_rank[i] += float(determined.sum())
            for name, vector in vectors.items():
                self.bands[name][i] += band_powers(vector, self.shape).sum(0).cpu()
                parts[name].append(vector)
        for name, vectors_of in parts.items():
            stacked = torch.stack(vectors_of)                                       # (網路數, N, D)
            self.grams[name] += (torch.einsum("and,bnd->ab", stacked, stacked) / stacked.shape[-1]).cpu()
        self.images += n

    def record(self) -> dict:
        if self.images == 0:
            raise ValueError("還沒有累計任何影像")
        # 用除的而不是乘倒數：`full_rank` 在全部影像都定得出權重時要恰好是 1.0，讀表的那一端拿它判斷權重能不能讀。
        weight = [float(total / count) if count > 0 else None for total, count in zip(self.weight_sum, self.full_rank)]
        return {
            "images": self.images,
            **{name: (values / self.images).tolist() for name, values in self.energies.items()},
            "weight_true": weight,
            "full_rank": (self.full_rank / self.images).tolist(),
            "bands": {name: (values / self.images).tolist() for name, values in self.bands.items()},
            "gram": {name: (values / self.images).tolist() for name, values in self.grams.items()},
        }


def network_labels(seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[str]:
    """類別掃描紀錄裡網路的順序：`unet0`、…、`dit2`，骨幹在外、種子在內。"""
    return [f"{backbone}{seed}" for backbone in BACKBONES for seed in seeds]


__all__ = [
    "AffineHull",
    "BAND_NAMES",
    "GuidedSet",
    "HIGH_BOUND",
    "LOW_BOUND",
    "ON_AXIS_BOUND",
    "PROJECTION_NOISE",
    "PROJECTION_RCOND",
    "SAMPLER",
    "STEPS",
    "SWEEP_ENERGIES",
    "SWEEP_PARTS",
    "SWEEP_REAL_PER_CLASS",
    "SWEEP_TIMESTEPS",
    "SWEEP_TRAJECTORY_PER_CLASS",
    "SweepAccumulator",
    "WINDOWS",
    "affine_hull",
    "affine_projection",
    "axis_position",
    "band_powers",
    "control_valid",
    "displacement_reference",
    "distance",
    "fd_between",
    "mostly_off_axis",
    "network_labels",
    "on_axis",
    "pixel_statistics",
    "plane_power",
    "project_on_hull",
    "pure_cell_ids",
    "pure_displacements",
    "rulers",
    "transplant_attribution",
    "transplant_score",
    "transplant_sets",
    "transplant_validity",
    "window_outcome",
    "window_score",
    "window_sets",
    "window_timesteps",
]
