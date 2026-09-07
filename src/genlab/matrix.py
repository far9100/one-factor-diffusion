# 實驗矩陣：§6 的 108 個格位、cell id 的文法，以及全部推導種子。
"""每個 cell 的身分與它用到的種子。

cell id 是整個專案的主鍵：檔名（`generated/{cell_id}.pt`、`results/cells/{cell_id}.json`）、
`tstr_seed` 的來源、以及聚合表的每一列都靠它。所以它必須能無歧義地反解回欄位，
而且不能有兩個不同的設定映到同一個 id——否則在「永不覆寫」的規則下，
第二次執行會被靜默跳過並沿用第一次的數字。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from genlab.config import EvalConfig, default_profile
from genlab.utils import derive_seed


MODELS = ("ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel")
SAMPLERS = ("ancestral", "ddim", "euler")
TRAIN_SEEDS = (0, 1, 2)

# axis 無法從模型名或取樣器名單獨推出來：ddpm_unet_pixel 配 ancestral 是基準，
# 配 ddim 就是軸向 A。§4.8 把這張對照表定為規範，這裡是它的唯一實作。
AXIS_BY_MODEL_SAMPLER = {
    ("ddpm_unet_pixel", "ancestral"): "baseline",
    ("ddpm_unet_pixel", "ddim"): "A",
    ("fm_unet_pixel", "euler"): "B",
    ("ddpm_unet_latent", "ancestral"): "C",
    ("ddpm_dit_pixel", "ancestral"): "D",
}

# 取樣器名是純字母、步數是純數字，兩者相連仍可切開；模型名只含底線不含連字號，
# 所以用連字號切欄位不會誤傷模型名。
_CELL_RE = re.compile(r"^(?P<model>[a-z_]+)-(?P<sampler>[a-z]+)(?P<steps>\d+)-w(?P<w>[\d.]+)-s(?P<seed>\d+)$")


def format_w(w: float) -> str:
    """把 guidance 權重格式化成 cell id 用的一位小數。

    這個格式是有損的：2.25 會變成 "2.2"（Python 用 banker's rounding）。
    在「永不覆寫」的規則下，那會讓 w = 2.25 的執行被當成 w = 2.2 而靜默跳過，
    然後繼承另一格的數字。所以這裡拒絕任何一位小數表示不了的權重。
    """
    text = f"{w:.1f}"
    if float(text) != float(w):
        raise ValueError(
            f"guidance 權重 {w!r} 無法用一位小數無損表示（會變成 {text}），"
            "而 cell id 用的就是一位小數；請改用一位小數的權重，或先修改 §4.8 的文法"
        )
    return text


def make_cell_id(model: str, sampler: str, steps: int, w: float, train_seed: int) -> str:
    if model not in MODELS:
        raise ValueError(f"未知模型 {model!r}；§4.8 定義的是 {MODELS}")
    if sampler not in SAMPLERS:
        raise ValueError(f"未知取樣器 {sampler!r}；§4.8 定義的是 {SAMPLERS}")
    if steps <= 0:
        raise ValueError(f"步數必須為正，收到 {steps}")
    return f"{model}-{sampler}{steps}-w{format_w(w)}-s{train_seed}"


def axis_of(model: str, sampler: str) -> str:
    try:
        return AXIS_BY_MODEL_SAMPLER[(model, sampler)]
    except KeyError:
        raise ValueError(f"(model, sampler) = ({model!r}, {sampler!r}) 不在 §4.8 的 axis 對照表內") from None


@dataclass(frozen=True)
class Cell:
    """矩陣裡的一格：一個生成集合加上一次完整評估。"""

    model: str
    sampler: str
    steps: int
    w: float
    train_seed: int

    @property
    def cell_id(self) -> str:
        return make_cell_id(self.model, self.sampler, self.steps, self.w, self.train_seed)

    @property
    def axis(self) -> str:
        return axis_of(self.model, self.sampler)

    @property
    def gen_seed(self) -> int:
        return gen_seed(self.model, self.train_seed)

    @property
    def tstr_seed(self) -> int:
        return tstr_seed(self.cell_id)

    @property
    def nfe(self) -> int:
        """每張影像的網路呼叫次數。

        w = 1 就是純條件生成，conditional 與 unconditional 的組合會化簡成
        conditional 本身，所以那一次雙倍前向可以省掉（§4.2）。
        """
        return self.steps * (2 if self.w != 1.0 else 1)


def parse_cell_id(cell_id: str) -> Cell:
    m = _CELL_RE.match(cell_id)
    if m is None:
        raise ValueError(f"cell id {cell_id!r} 不符合 §4.8 的文法 {{model}}-{{sampler}}{{steps}}-w{{w}}-s{{seed}}")
    model = m.group("model")
    sampler = m.group("sampler")
    if model not in MODELS:
        raise ValueError(f"cell id {cell_id!r} 內的模型 {model!r} 不在 {MODELS}")
    if sampler not in SAMPLERS:
        raise ValueError(f"cell id {cell_id!r} 內的取樣器 {sampler!r} 不在 {SAMPLERS}")
    return Cell(
        model=model,
        sampler=sampler,
        steps=int(m.group("steps")),
        w=float(m.group("w")),
        train_seed=int(m.group("seed")),
    )


# --------------------------------------------------------------------------------------
# 推導種子（§4.8）
# --------------------------------------------------------------------------------------


def gen_seed(model: str, train_seed: int) -> int:
    """生成用的初始雜訊種子。

    刻意「不」依賴 steps 與 w：DDIM（η = 0）與 Euler 都是確定性映射 x_T → x_0，
    步數圖想看的正是同一條軌跡隨 N 收斂。如果每個步數點各自抽一批獨立的 x_T，
    點與點之間的差異就混進了與 FD 有限樣本地板同量級的蒙地卡羅噪音，
    而 guidance 圖的誤差棒只含訓練種子的散布，吸收不了這一項。
    改成每個訓練網路一批雜訊，整組曲線就變成配對比較，而且不花任何額外成本。
    """
    return derive_seed(f"gen|{model}|s{train_seed}")


def tstr_seed(cell_id: str) -> int:
    """TSTR 分類器的種子。這一個仍逐 cell 變動：每格本來就要從頭訓練一個新分類器。"""
    return derive_seed(f"tstr|{cell_id}")


def real_ceiling_subset_seed(index: int) -> int:
    """真實天花板第 index 次重複所用的子集種子。

    索引一定要內插進字串。若寫成字面的 "real_ceiling|subset|s"，三次重複會抽到
    同一個子集、同一個 TSTR 種子，於是三次結果逐位元相同，天花板的標準差恆為 0——
    主要指標的參考線就此失去誤差棒，而且不會有任何錯誤訊息。
    """
    return derive_seed(f"real_ceiling|subset|{index}")


def real_ceiling_tstr_seed(index: int) -> int:
    return derive_seed(f"real_ceiling|tstr|{index}")


def ae_scale_seed(train_seed: int) -> int:
    """估計 `scale_factor` 時掃描訓練集那一遍所用的種子（§4.4）。"""
    return derive_seed(f"ae_scale|s{train_seed}")


def memorization_split_seed() -> int:
    """把真實測試集切成校準半與量測半的種子（§4.7 第 4 項）。"""
    return derive_seed("memorization|split")


# --------------------------------------------------------------------------------------
# §6 的矩陣
# --------------------------------------------------------------------------------------


def build_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """回傳 §6 的全部 108 格，順序固定。

    七個家族：四個模型各自在自己的原生取樣器上掃 guidance，
    再加上 DDIM 與 Euler 在 w_main 上的步數掃描。
    """
    cfg = evaluation if evaluation is not None else default_profile().evaluation
    w_grid = cfg.w_grid
    w_main = cfg.w_main
    ancestral = cfg.ancestral_steps
    extra_steps = tuple(s for s in cfg.step_grid if s != 50)

    families: list[tuple[str, str, tuple[int, ...], tuple[float, ...]]] = [
        ("ddpm_unet_pixel", "ancestral", (ancestral,), w_grid),
        ("ddpm_unet_pixel", "ddim", (50,), w_grid),
        ("ddpm_unet_pixel", "ddim", extra_steps, (w_main,)),
        ("fm_unet_pixel", "euler", (50,), w_grid),
        ("fm_unet_pixel", "euler", extra_steps, (w_main,)),
        ("ddpm_unet_latent", "ancestral", (ancestral,), w_grid),
        ("ddpm_dit_pixel", "ancestral", (ancestral,), w_grid),
    ]

    cells: list[Cell] = []
    for model, sampler, step_values, w_values in families:
        for steps in step_values:
            for w in w_values:
                for train_seed in TRAIN_SEEDS:
                    cells.append(Cell(model, sampler, steps, w, train_seed))
    return cells


__all__ = [
    "AXIS_BY_MODEL_SAMPLER",
    "MODELS",
    "SAMPLERS",
    "TRAIN_SEEDS",
    "Cell",
    "ae_scale_seed",
    "axis_of",
    "build_matrix",
    "format_w",
    "gen_seed",
    "make_cell_id",
    "memorization_split_seed",
    "parse_cell_id",
    "real_ceiling_subset_seed",
    "real_ceiling_tstr_seed",
    "tstr_seed",
]
