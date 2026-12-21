# 實驗矩陣：MNIST 的 §6 主矩陣 153 格（Phase 8 之前的 108 格在前，Phase 9 的 6 格在最後）與消融格位、CIFAR-10 三個執行目錄的矩陣
# （先導 22 格、研究 150 格、主資料集 301 格；`build_matrix()` 依工作目錄的標記分派）、cell id 的文法，以及全部推導種子。
"""每個 cell 的身分與它用到的種子。

cell id 是整個專案的主鍵：檔名（`generated/{cell_id}.pt`、`results/cells/{cell_id}.json`）、
`tstr_seed` 的來源、以及聚合表的每一列都靠它。所以它必須能無歧義地反解回欄位，
而且不能有兩個不同的設定映到同一個 id——否則在「永不覆寫」的規則下，
第二次執行會被靜默跳過並沿用第一次的數字。

文法是 `{model}-{sampler}{steps}-{knob}{value}-s{seed}`（§4.8）：擴散模型的旋鈕是 guidance 權重 w，
VAE 與 C-link 的是先驗溫度 tau，GAN 的是截斷閾值 psi。旋鈕由取樣器決定，不是自由欄位。
擴散格位的 id 因此就是 `{model}-{sampler}{steps}-w{w}-s{seed}`，MNIST 矩陣最早的 108 個 id 都是這個形狀。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from genlab.config import EvalConfig, dataset_name, default_profile, get_profile, run_marker
from genlab.utils import derive_seed


# 四個擴散模型（Phase 1 到 6）與 Phase 8 的四個家族。`ae_prior_latent` 沒有自己的網路：
# 它是軸向 C 的自編碼器 `ae_s0.pt` 配上三種先驗（§1.2 的 C-link）。它不叫 `ae_s0`，
# 因為 checkpoint 的命名會在模型名後面再接 `_s{seed}`，模型名本身不能帶那個後綴。
DIFFUSION_MODELS = ("ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel")
PHASE8_MODELS = ("cvae_bern_pixel", "cgan_sn_pixel", "cgan_mlp2014_pixel", "ae_prior_latent")
MODELS = DIFFUSION_MODELS + PHASE8_MODELS

# `heun` 與 `midpoint`（Phase 17，§4.6）：Flow Matching 權重上的兩個二階積分器，每步呼叫網路兩次。
# `midpoint` 是 `heun` 的備案（作者 2026-10-06 核准）：Heun 最後一步在 t = 1 的修正會留下雜訊，中點法不碰 t = 1。
# 另有基準（ε）權重上的三個（Phase 18，§4.6）：`ddimmid` 是 DDIM 的二階對應，`ddimflow` 是 DDIM 走 Flow Matching 的
# 訊雜比格點，`midflow` 是那組格點上的中點法。名字只有字母，cell id 的文法才切得開（`ddimmid5` 是 ddimmid、5 步）。
DIFFUSION_SAMPLERS = ("ancestral", "ddim", "euler", "heun", "midpoint", "ddimmid", "ddimflow", "midflow")
# 每步的網路呼叫次數（§4.6 的 NFE 公式）；沒列的取樣器是一次。`Cell.nfe` 是全專案 NFE 的唯一來源。
MODEL_CALLS_PER_STEP = {"heun": 2, "midpoint": 2, "ddimmid": 2, "midflow": 2}
# 一次前向的取樣器（§4.6）：NFE 恆為 1，cell id 裡的 steps 固定寫 1。
ONE_SHOT_SAMPLERS = ("prior", "gauss", "gmm", "direct")
SAMPLERS = DIFFUSION_SAMPLERS + ONE_SHOT_SAMPLERS
TRAIN_SEEDS = (0, 1, 2)

# 旋鈕由取樣器決定（§4.2、§4.8）。`gauss` 與 `gmm` 沒有旋鈕，id 裡帶 `tau1.0` 只是為了
# 讓文法只有一種形狀。
KNOBS = ("w", "tau", "psi")
KNOB_BY_SAMPLER = {
    "ancestral": "w",
    "ddim": "w",
    "euler": "w",
    "heun": "w",
    "midpoint": "w",
    "ddimmid": "w",
    "ddimflow": "w",
    "midflow": "w",
    "prior": "tau",
    "gauss": "tau",
    "gmm": "tau",
    "direct": "psi",
}

# 每個旋鈕的恆等值（§4.2）：w = 1 是不做 CFG 的條件取樣、τ = 1 是模型自己的先驗、ψ = ∞ 是不截斷——
# 各家族的「未銳利化操作點」。主表的 w_main 是銳利化過的點；把家族放回各自的恆等值才是同一種操作點。
UNSHARPENED_KNOB_VALUE = {"w": 1.0, "tau": 1.0, "psi": math.inf}


def unsharpened_knob_value(knob: str) -> float:
    """旋鈕的恆等值（§4.2）；`aggregate.py` 的未銳利化操作點表用它選格位。"""
    return UNSHARPENED_KNOB_VALUE[knob]

# axis 無法從模型名或取樣器名單獨推出來：ddpm_unet_pixel 配 ancestral 是基準，
# 配 ddim 就是軸向 A。§4.8 把這張對照表定為規範，這裡是它的唯一實作。
AXIS_BY_MODEL_SAMPLER = {
    ("ddpm_unet_pixel", "ancestral"): "baseline",
    ("ddpm_unet_pixel", "ddim"): "A",
    ("fm_unet_pixel", "euler"): "B",
    ("ddpm_unet_latent", "ancestral"): "C",
    ("ddpm_dit_pixel", "ancestral"): "D",
    ("cvae_bern_pixel", "prior"): "E",
    ("cvae_bern_pixel", "gmm"): "E",
    ("cvae_bern_pixel", "gauss"): "E",
    ("cgan_sn_pixel", "direct"): "F",
    ("cgan_mlp2014_pixel", "direct"): "F0",
    ("ae_prior_latent", "prior"): "C-link",
    ("ae_prior_latent", "gauss"): "C-link",
    ("ae_prior_latent", "gmm"): "C-link",
    # Phase 11（§4.8）：先導的四個擴散列共用 50 步——潛空間與 DiT 的權重也走 DDIM。軸向仍由「換了什麼」決定。
    ("ddpm_unet_latent", "ddim"): "C",
    ("ddpm_dit_pixel", "ddim"): "D",
    # Phase 17（§4.8）：同一組 Flow Matching 權重換成二階積分器，仍是軸向 B 裡的比較。
    ("fm_unet_pixel", "heun"): "B",
    ("fm_unet_pixel", "midpoint"): "B",
    # Phase 18（§4.8）：基準的權重換取樣器，與 DDIM 一樣是軸向 A 裡的比較。
    ("ddpm_unet_pixel", "ddimmid"): "A",
    ("ddpm_unet_pixel", "ddimflow"): "A",
    ("ddpm_unet_pixel", "midflow"): "A",
}

# Phase 17（§4.8）：三個變因組合的配方，名字照 `{目標}_{骨幹}_{空間}`，各自從零訓練。它們自成一張表，不進
# `MODELS`／`DIFFUSION_MODELS`，軸向也不進上面那張表：MNIST 的矩陣、消融、訓練成本的 30 個配方、既有的 F 與 V 圖，
# 還有「軸向表裡配 euler 的模型就是 Flow Matching 的模型清單」這條測試，都靠那幾個清單——這裡加一個名字它們就全部跟著變。
# 名字的解析（`known_models`、`base_model`、`axis_of`、登錄表）讀每一張表。
COMBINATION_MODELS = ("fm_unet_latent", "ddpm_dit_latent", "fm_dit_latent")
COMBINATION_AXIS_BY_MODEL_SAMPLER = {
    ("fm_unet_latent", "euler"): "BC",
    ("ddpm_dit_latent", "ddim"): "CD",
    ("ddpm_dit_latent", "ancestral"): "CD",
    ("fm_dit_latent", "euler"): "BCD",
}


# --------------------------------------------------------------------------------------
# 消融變體（§6）：一個名字 = 一個基底模型 + 恰好一個被改掉的設定
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """消融變體：`base` 的哪一個設定區塊（`profile_field`）覆寫哪些欄位。

    變體有自己的 checkpoint 與訓練摘要（檔名就是變體名），評估時 `registry.config_for`
    把 `overrides` 套在 `profile` 的對應區塊上，所以一份 cell JSON 的 `metadata.config`
    就完整描述了它跑的是什麼。`trained = False` 的變體沿用基底的 checkpoint，
    只在取樣端改設定（`cvae_bern_pixel_gmm30` 只換 GMM 的分量數）。
    """

    base: str
    profile_field: str
    overrides: tuple[tuple[str, object], ...]
    trained: bool = True
    # Phase 11 的預算探針（§4.5）：從這個模型的 `_last.pt` 接著訓練，而不是從頭開始
    resume_from: str | None = None


def _v(base: str, field_name: str, *pairs: tuple[str, object], trained: bool = True) -> Variant:
    return Variant(base, field_name, tuple(pairs), trained)


VARIANTS: dict[str, Variant] = {
    # E-dz：潛碼維度（Kingma & Welling 2014 Fig. 2）
    "cvae_bern_pixel_dz2": _v("cvae_bern_pixel", "vae", ("d_z", 2)),
    "cvae_bern_pixel_dz10": _v("cvae_bern_pixel", "vae", ("d_z", 10)),
    "cvae_bern_pixel_dz50": _v("cvae_bern_pixel", "vae", ("d_z", 50)),
    "cvae_bern_pixel_dz200": _v("cvae_bern_pixel", "vae", ("d_z", 200)),
    # E-beta：KL 權重（Higgins et al. 2017）
    "cvae_bern_pixel_beta025": _v("cvae_bern_pixel", "vae", ("beta", 0.25)),
    "cvae_bern_pixel_beta05": _v("cvae_bern_pixel", "vae", ("beta", 0.5)),
    "cvae_bern_pixel_beta2": _v("cvae_bern_pixel", "vae", ("beta", 2.0)),
    "cvae_bern_pixel_beta4": _v("cvae_bern_pixel", "vae", ("beta", 4.0)),
    # E-lik：似然與資料表示法成對地換（Loaiza-Ganem & Cunningham 2019；Theis et al. 2016；Rybkin et al. 2021）。
    # `cvae_cb_pixel`（continuous Bernoulli 配灰階）沒過閘門 G-E(iii)，所以不當主設定、列在消融；名字不加基底前綴，
    # 因為它三個種子的 checkpoint、訓練摘要與格位紀錄都以這個名字存在消融目錄（CHANGELOG 2026-09-14-12）。
    "cvae_cb_pixel": _v("cvae_bern_pixel", "vae", ("likelihood", "cb"), ("data", "grey")),
    "cvae_bern_pixel_cbdeq": _v("cvae_bern_pixel", "vae", ("likelihood", "cb"), ("data", "dequantise")),
    "cvae_bern_pixel_cbwarp": _v("cvae_bern_pixel", "vae", ("likelihood", "cb"), ("data", "warp")),
    # γ = 0.01 是作者原意（Phase 9）；與 `cvae_bern_pixel_cbwarp`（γ = 0.1）只差 warp_gamma 這一個設定
    "cvae_bern_pixel_cbwarp001": _v("cvae_bern_pixel", "vae", ("likelihood", "cb"), ("data", "warp"), ("warp_gamma", 0.01)),
    "cvae_bern_pixel_sigma": _v("cvae_bern_pixel", "vae", ("likelihood", "gaussian"), ("data", "grey")),
    # E-gate：事後密度的分量數（Ghosh et al. 2020）；K = 1 的全共變異高斯就是 `gauss` 取樣器
    "cvae_bern_pixel_gmm30": _v("cvae_bern_pixel", "gmm", ("components", 30), trained=False),
    # C-cov：C-link 的事後密度換成 K = 1 的對角高斯，分開「分量數」與「對角共變異」兩個變因
    # （ae_s0 的潛碼每類有 81 % 的共變異能量在非對角上；CHANGELOG 2026-09-14-27）
    "ae_prior_latent_k1": _v("ae_prior_latent", "gmm", ("components", 1), trained=False),
    # F-ema：沒有 G-EMA 就沒有「平均後的權重配 live 統計量」的錯配，standing statistics 一併關掉
    "cgan_sn_pixel_noema": _v("cgan_sn_pixel", "gan", ("ema_decay", 0.0), ("standing_stats_batches", 0)),
    # F-sn：拿掉 spectral norm（保留 hinge）；拿掉 spectral norm 且換非飽和損失
    "cgan_sn_pixel_nosn": _v("cgan_sn_pixel", "gan", ("spectral_norm", False)),
    "cgan_sn_pixel_nosnns": _v("cgan_sn_pixel", "gan", ("spectral_norm", False), ("loss", "ns")),
    # F-ndis：D／G 更新比
    "cgan_sn_pixel_ndis1": _v("cgan_sn_pixel", "gan", ("n_dis", 1)),
    "cgan_sn_pixel_ndis5": _v("cgan_sn_pixel", "gan", ("n_dis", 5)),
    # F-cond：Mirza 式的串接條件
    "cgan_sn_pixel_concat": _v("cgan_sn_pixel", "gan", ("conditioning", "concat")),
    # F-orth：G 的正交正則（Brock et al. 2019）
    "cgan_sn_pixel_orth": _v("cgan_sn_pixel", "gan", ("orthogonal_beta", 1e-4)),
    # F-r1：原版 GAN 加 R1、換 Adam、用 minimax 損失
    "cgan_mlp2014_pixel_r1": _v("cgan_mlp2014_pixel", "gan2014", ("r1_gamma", 10.0)),
    "cgan_mlp2014_pixel_adam": _v(
        "cgan_mlp2014_pixel", "gan2014",
        ("optimizer", "adam"), ("lr", 2e-4), ("betas", (0.5, 0.999)), ("lr_decay", 1.0), ("lr_min", 0.0),
    ),
    "cgan_mlp2014_pixel_minimax": _v("cgan_mlp2014_pixel", "gan2014", ("loss", "minimax")),
}


# Phase 11 的預算探針（plan.md §4.5、§4.8）：同一個網路訓練得更久。每一個都從前一個的 `_last.pt` 接著訓練，
# 所以 2 倍預算的網路在第 48 個 epoch 之前就是協定的那一個；epoch 數是 CIFAR-10 的 48 的兩倍與四倍。
# 放在自己的表裡而不是 `VARIANTS`：MNIST 的變體清單、配方清單與消融矩陣都讀 `VARIANTS`，一個都不能多。
PILOT_VARIANTS: dict[str, Variant] = {
    "ddpm_unet_pixel_b2": Variant("ddpm_unet_pixel", "train", (("epochs", 96),), resume_from="ddpm_unet_pixel"),
    "ddpm_unet_pixel_b4": Variant("ddpm_unet_pixel", "train", (("epochs", 192),), resume_from="ddpm_unet_pixel_b2"),
    "ddpm_dit_pixel_b2": Variant("ddpm_dit_pixel", "train", (("epochs", 96),), resume_from="ddpm_dit_pixel"),
    # Phase 12 任務 3(c)：DiT 的 4 倍預算，與基準的 1×／2×／4× 並列回答「DiT 在協定預算下是不是還沒訓練夠」。
    # 它屬於先導目錄的預算探針家族（1× = 48 個 epoch），不是研究主表的一列。
    "ddpm_dit_pixel_b4": Variant("ddpm_dit_pixel", "train", (("epochs", 192),), resume_from="ddpm_dit_pixel_b2"),
}
# Phase 18 的三個變體（plan.md §4.8），只屬於主資料集目錄；基底是 Phase 15 的潛空間配方與 Phase 17 的組合配方。
# 兩個預算探針由種子 0 跑完的網路接著訓練到 384 個 epoch（那個目錄的預算是 192），回答「潛空間的兩個 ε 配方在這個預算下
# 還有沒有在進步，DiT 減 U-Net 的差會不會跟著變」；`ddpm_dit_latent_p2` 把潛空間 DiT 的 patch 由 1 換成 2，
# 每次前向的計算量因此接近潛空間 U-Net（patch 1 是它的四倍多），從零訓練。
PRIMARY_VARIANTS: dict[str, Variant] = {
    "ddpm_unet_latent_b8": Variant("ddpm_unet_latent", "train", (("epochs", 384),), resume_from="ddpm_unet_latent"),
    "ddpm_dit_latent_b8": Variant("ddpm_dit_latent", "train", (("epochs", 384),), resume_from="ddpm_dit_latent"),
    "ddpm_dit_latent_p2": Variant("ddpm_dit_latent", "dit", (("patch_size", 2),)),
}
# 名字的解析讀每一張表；會「列舉」變體的地方（消融矩陣、配方清單、reproduce.sh）只讀 `VARIANTS`。
ALL_VARIANTS: dict[str, Variant] = {**VARIANTS, **PILOT_VARIANTS, **PRIMARY_VARIANTS}


# E-lik 的五列（§6）：每列報 τ = 1 的 prior 與 gmm 取樣器、三個種子，同一個解碼器換先驗，不掃銳利化點。
E_LIK_VARIANTS = (
    "cvae_cb_pixel", "cvae_bern_pixel_cbdeq", "cvae_bern_pixel_cbwarp", "cvae_bern_pixel_cbwarp001", "cvae_bern_pixel_sigma",
)


def known_models() -> tuple[str, ...]:
    """§4.8 的模型名加上全部的變體名（消融的、Phase 11 預算探針的、Phase 18 主資料集目錄的），以及 Phase 17 的組合配方。"""
    return MODELS + tuple(ALL_VARIANTS) + COMBINATION_MODELS


def base_model(model: str) -> str:
    """變體回到它的基底模型；非變體回傳自己。未知名字丟 ValueError。"""
    if model in MODELS or model in COMBINATION_MODELS:
        return model
    if model in ALL_VARIANTS:
        return ALL_VARIANTS[model].base
    raise ValueError(f"未知模型 {model!r}；§4.8 定義的是 {MODELS}，變體是 {tuple(ALL_VARIANTS)}")


# --------------------------------------------------------------------------------------
# cell id 文法（§4.8）
# --------------------------------------------------------------------------------------

# 模型名允許數字（`cgan_mlp2014_pixel`、`cvae_bern_pixel_dz2`）：連字號是唯一的欄位分隔符，
# 模型名不含連字號、取樣器名只有字母，所以仍可無歧義切開。value 是最多兩位的小數或 `inf`。
_CELL_RE = re.compile(
    r"^(?P<model>[a-z][a-z0-9_]*)-(?P<sampler>[a-z]+)(?P<steps>\d+)"
    r"-(?P<knob>w|tau|psi)(?P<value>[\d.]+|inf)-s(?P<seed>\d+)$"
)


def format_knob_value(value: float) -> str:
    """把旋鈕值格式化成 cell id 用的最短無損小數（一位，不夠才兩位）；正無限大寫成 `inf`。

    定長格式是有損的：2.125 印成兩位會變成 "2.12"（Python 用 banker's rounding）。
    在「永不覆寫」的規則下，那會讓 w = 2.125 的執行被當成 w = 2.12 而靜默跳過，
    然後繼承另一格的數字。所以這裡拒絕任何兩位小數表示不了的值。

    允許第二位小數，是因為 `tau_grid` 的 0.85 一位小數印不出來，而它是
    §4.9 的 protocol constant。一位小數優先，所以一位就夠的值（例如 w = 2）仍印成 `2.0` 而不是 `2.00`，
    與 MNIST 矩陣既有的 id 一致。
    """
    if math.isinf(value) and value > 0:
        return "inf"
    for digits in (1, 2):
        text = f"{value:.{digits}f}"
        if float(text) == float(value):
            return text
    raise ValueError(
        f"旋鈕值 {value!r} 無法用兩位以內的小數無損表示（會變成 {value:.2f}），"
        "而 cell id 用的就是那個字串；請改用兩位以內小數的值，或先修改 §4.8 的文法"
    )


# 別名：w 就是旋鈕的一種，以 w 為名的呼叫點沿用它。
format_w = format_knob_value


def _validate(model: str, sampler: str, steps: int, knob: str, value: float) -> None:
    if model not in known_models():
        raise ValueError(f"未知模型 {model!r}；§4.8 定義的是 {MODELS}，變體是 {tuple(ALL_VARIANTS)}")
    if sampler not in SAMPLERS:
        raise ValueError(f"未知取樣器 {sampler!r}；§4.8 定義的是 {SAMPLERS}")
    if steps <= 0:
        raise ValueError(f"步數必須為正，收到 {steps}")
    expected = KNOB_BY_SAMPLER[sampler]
    if knob != expected:
        raise ValueError(f"取樣器 {sampler!r} 的旋鈕是 {expected!r}，不是 {knob!r}（§4.8）")
    if sampler in ONE_SHOT_SAMPLERS and steps != 1:
        raise ValueError(f"取樣器 {sampler!r} 是一次前向，steps 必須是 1，收到 {steps}")
    if math.isinf(value) and knob != "psi":
        raise ValueError(f"只有 psi 可以是無限大，旋鈕 {knob!r} 不行")
    if math.isnan(value) or value < 0:
        raise ValueError(f"旋鈕值必須是非負的實數，收到 {value!r}")


def make_cell_id(
    model: str, sampler: str, steps: int, value: float, train_seed: int, *, knob: str | None = None
) -> str:
    """組 cell id。第四個位置引數是旋鈕值（擴散模型就是 w）；旋鈕名由取樣器決定。"""
    knob = KNOB_BY_SAMPLER.get(sampler, "w") if knob is None else knob
    _validate(model, sampler, steps, knob, float(value))
    return f"{model}-{sampler}{steps}-{knob}{format_knob_value(float(value))}-s{train_seed}"


def axis_of(model: str, sampler: str) -> str:
    """變體繼承基底模型的 axis；Phase 17 的組合配方查自己的表。"""
    key = (base_model(model), sampler)
    if key in COMBINATION_AXIS_BY_MODEL_SAMPLER:
        return COMBINATION_AXIS_BY_MODEL_SAMPLER[key]
    try:
        return AXIS_BY_MODEL_SAMPLER[key]
    except KeyError:
        raise ValueError(f"(model, sampler) = ({model!r}, {sampler!r}) 不在 §4.8 的 axis 對照表內") from None


def main_knob_value(knob: str, evaluation: EvalConfig | None = None) -> float:
    """每個旋鈕的主值：w_main、tau_main、psi_main（§4.7 結尾）。"""
    cfg = evaluation if evaluation is not None else default_profile().evaluation
    return {"w": cfg.w_main, "tau": cfg.tau_main, "psi": cfg.psi_main}[knob]


@dataclass(frozen=True)
class Cell:
    """矩陣裡的一格：一個生成集合加上一次完整評估。

    `w` 保留為第四個位置欄位，既有的呼叫點與測試都不必改；非 w 旋鈕的格位 `w` 是 None，
    `knob` 與 `knob_value` 說明它是哪個旋鈕的哪個值。w 格位的 `knob_value` 在建構時
    自動等於 `w`，所以讀旋鈕值一律用 `value`，不必分家族。
    """

    model: str
    sampler: str
    steps: int
    w: float | None
    train_seed: int
    knob: str = "w"
    knob_value: float | None = None

    def __post_init__(self) -> None:
        if self.knob == "w":
            if self.w is None:
                raise ValueError("旋鈕是 w 的格位必須給 w")
            object.__setattr__(self, "knob_value", float(self.w))
        else:
            if self.knob_value is None:
                raise ValueError(f"旋鈕是 {self.knob!r} 的格位必須給 knob_value")
            if self.w is not None:
                raise ValueError("非 w 旋鈕的格位 w 必須是 None：兩個欄位不能同時有值")
            object.__setattr__(self, "knob_value", float(self.knob_value))
        _validate(self.model, self.sampler, self.steps, self.knob, self.knob_value)

    @classmethod
    def of(cls, model: str, sampler: str, steps: int, knob: str, value: float, train_seed: int) -> "Cell":
        """依旋鈕名建格位；w 走位置欄位，其餘走 `knob_value`。"""
        if knob == "w":
            return cls(model, sampler, steps, float(value), train_seed)
        return cls(model, sampler, steps, None, train_seed, knob=knob, knob_value=float(value))

    @property
    def value(self) -> float:
        """旋鈕值，不分家族。"""
        assert self.knob_value is not None
        return self.knob_value

    @property
    def knob_value_json(self) -> float | None:
        """寫進 JSON 的旋鈕值：JSON 沒有無限大，ψ = ∞ 寫成 null，讀取端由 cell_id 還原（§4.8）。"""
        return None if math.isinf(self.value) else self.value

    def is_main(self, evaluation: EvalConfig | None = None) -> bool:
        """是不是這個旋鈕的主值格位（主表、`memorization.nearest`、V1／V11／V12 的選格條件）。"""
        return self.value == main_knob_value(self.knob, evaluation)

    @property
    def cell_id(self) -> str:
        return make_cell_id(self.model, self.sampler, self.steps, self.value, self.train_seed, knob=self.knob)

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
        conditional 本身，所以那一次雙倍前向可以省掉（§4.2）。一次前向的取樣器
        沒有 guidance，NFE 恆為 1（§4.6）。Heun 與中點法每步取兩次速度，再乘 2（Phase 17）。
        """
        if self.sampler in ONE_SHOT_SAMPLERS:
            return 1
        return self.steps * MODEL_CALLS_PER_STEP.get(self.sampler, 1) * (2 if self.w != 1.0 else 1)


def parse_cell_id(cell_id: str) -> Cell:
    m = _CELL_RE.match(cell_id)
    if m is None:
        raise ValueError(
            f"cell id {cell_id!r} 不符合 §4.8 的文法 {{model}}-{{sampler}}{{steps}}-{{knob}}{{value}}-s{{seed}}"
        )
    model = m.group("model")
    sampler = m.group("sampler")
    if model not in known_models():
        raise ValueError(f"cell id {cell_id!r} 內的模型 {model!r} 不在 {MODELS} 也不是變體")
    if sampler not in SAMPLERS:
        raise ValueError(f"cell id {cell_id!r} 內的取樣器 {sampler!r} 不在 {SAMPLERS}")
    return Cell.of(
        model,
        sampler,
        int(m.group("steps")),
        m.group("knob"),
        float(m.group("value")),
        int(m.group("seed")),
    )


def cell_knob(cell_json: dict) -> tuple[str, float]:
    """從一份 cell JSON 讀回 (旋鈕名, 旋鈕值)。

    一律由 `cell_id` 反解，不信任 `knob`／`knob_value` 兩個鍵：Phase 8 之前寫出的 108 份
    JSON 沒有那兩個鍵（且依 §2.4 第 3 條永不手改），而 ψ = ∞ 的 `knob_value` 是 null。
    `cell_id` 是主鍵，兩種情況都由它還原。
    """
    cell = parse_cell_id(cell_json["cell_id"])
    return cell.knob, cell.value


# --------------------------------------------------------------------------------------
# 推導種子（§4.8）
# --------------------------------------------------------------------------------------


def gen_seed(model: str, train_seed: int) -> int:
    """生成用的初始雜訊種子。

    刻意「不」依賴 steps 與旋鈕值：DDIM（η = 0）與 Euler 都是確定性映射 x_T → x_0，
    步數圖想看的正是同一條軌跡隨 N 收斂。如果每個步數點各自抽一批獨立的 x_T，
    點與點之間的差異就混進了與 FD 有限樣本地板同量級的蒙地卡羅噪音，
    而 guidance 圖的誤差棒只含訓練種子的散布，吸收不了這一項。
    每個訓練網路只用一批雜訊，整組曲線就變成配對比較，而且不花任何額外成本。
    τ 與 ψ 曲線同理：同一批 ε 乘不同的 τ、同一批 u 反解到不同的 ψ（§4.6）。
    """
    return derive_seed(f"gen|{model}|s{train_seed}")


def tstr_seed(cell_id: str) -> int:
    """TSTR 分類器的種子。這一個仍逐 cell 變動：每格本來就要從頭訓練一個新分類器。"""
    return derive_seed(f"tstr|{cell_id}")


def fit_seed(model: str, train_seed: int) -> int:
    """`gauss`／`gmm` 取樣器在生成時擬合事後密度所用的種子（§4.6、§4.8）。"""
    return derive_seed(f"fit|{model}|s{train_seed}")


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
    """工作目錄的矩陣（plan.md §3.2 的標記決定）：倉庫根目錄是 §6 的主矩陣（`build_main_matrix`），
    CIFAR-10 的先導目錄是 `build_pilot_matrix`，CIFAR-10 且 `study = main` 的目錄是 Phase 12 的
    `build_cifar10_study_matrix`，`study = primary` 的目錄是 Phase 13 的 `build_cifar10_primary_matrix`。
    執行、盤點與彙整都讀這一個。"""
    marker = run_marker()
    if marker.dataset == "cifar10":
        if marker.study == "primary":
            return build_cifar10_primary_matrix(evaluation)
        return build_cifar10_study_matrix(evaluation) if marker.study == "main" else build_pilot_matrix(evaluation)
    return build_main_matrix(evaluation)


def build_cifar10_primary_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """Phase 13 起的主資料集矩陣（plan.md §6），三個訓練種子，寫到 `runs/cifar10_primary/results/cells/`。

    每個擴散設定都在**兩個協定取樣器**上（§4.9 Phase 13 第 4 點）：它那一族的 50 步確定性取樣器（DDIM-50；
    Flow Matching 是 Euler-50）與 1000 步的取樣器（祖先取樣走完 T = 1000；Flow Matching 用同樣步數的 Euler），
    w = 1 與 w_main 各三個種子。同一組權重上兩個取樣器的差，在基準的權重上就是軸向 A。

    順序固定、只往後附加：Phase 13 的基準 12 格在前（它們已有 JSON，`run_matrix.py` 靠 id 跳過，id 與位置都不能動），
    Phase 14 的 Flow Matching（軸向 B）與 DiT（軸向 D）各 12 格接在後面，共 36 格；Phase 15 再接潛空間（軸向 C）的
    12 格與兩個家族各 3 格，共 54 格。

    E 與 F 是一次前向的家族（§4.9 Phase 15）：沒有第二個取樣器，各只在自己旋鈕的主值上（τ_main、ψ_main）——
    那個主值同時是恆等值（§4.2），所以它們在主表只有一列，不像擴散設定有 w_main 與 w = 1 兩個點。
    E 是高斯似然的 `cvae_bern_pixel_sigma`（Phase 11 起 CIFAR-10 的 E）。

    Phase 16 接上網格的 102 格，共 156 格（§4.9 Phase 16）：四個擴散設定的 w 網格走 50 步的確定性取樣器
    （w_grid 裡 1 與 w_main 以外的值；1000 步的取樣器不掃 w）、基準權重的 DDIM 與 Flow Matching 的 Euler 在 50 以外的步數
    （w_main）、E 的 τ 網格與 `gmm` 取樣器、F 的 ψ 網格、C-link 的三個先驗。這些格位不需要任何新的網路。
    補完之後這張表就是 Phase 12 研究矩陣的 150 格（同樣的 id）加上 Phase 14 的 Euler-1000 六格。

    Phase 17 在這 156 格之後再往後接 90 格，共 246 格（§4.9 Phase 17）：Flow Matching 權重上的 Heun 12 格與 w = 1 的
    對照 9 格（`_phase17_integrator_cells`），三個組合配方的 54 格（`_phase17_combination_cells`），最後是中點法的 15 格
    （`_phase17_midpoint_cells`，Heun 的備案，作者 2026-10-06 核准；接在最後是因為前面的格位已經有了位置）。
    前 156 個 id 與位置不動。

    Phase 18 在這 246 格之後接基準權重上三個新取樣器的 33 格（`_phase18_integrator_cells`，§4.9 Phase 18），
    再接潛空間 DiT 兩個對照的 22 格（`_phase18_latent_dit_cells`），共 301 格。前 246 個 id 與位置不動。
    """
    cfg = evaluation if evaluation is not None else get_profile(False).evaluation
    long_steps = cfg.ancestral_steps  # 協定是 T = 1000；冒煙設定的 T 較小，Flow Matching 的 Euler 跟著用同一個步數
    families = (
        ("ddpm_unet_pixel", (("ddim", PILOT_STEPS), ("ancestral", long_steps))),   # Phase 13：基準（兩者之差是軸向 A）
        ("fm_unet_pixel", (("euler", PILOT_STEPS), ("euler", long_steps))),        # Phase 14：軸向 B
        ("ddpm_dit_pixel", (("ddim", PILOT_STEPS), ("ancestral", long_steps))),    # Phase 14：軸向 D
        ("ddpm_unet_latent", (("ddim", PILOT_STEPS), ("ancestral", long_steps))),  # Phase 15：軸向 C
    )
    cells: list[Cell] = []
    for model, samplers in families:
        for sampler, steps in samplers:
            for w in (1.0, cfg.w_main):
                for train_seed in TRAIN_SEEDS:
                    cells.append(Cell(model, sampler, steps, w, train_seed))
    # Phase 15：兩個家族，各在旋鈕的主值上、三個種子
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cvae_bern_pixel_sigma", "prior", 1, "tau", cfg.tau_main, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cgan_sn_pixel", "direct", 1, "psi", cfg.psi_main, train_seed))

    # Phase 16：網格。每一段都只列「還沒有」的旋鈕值——w = 1 與 w_main、50 步、τ_main、ψ_main 的格位在上面，
    # 重列一次就會出現兩個同 id 的格位。順序固定，之後只能再往後附加。
    grid_ws = tuple(w for w in cfg.w_grid if w not in (1.0, cfg.w_main))
    for model, sampler in (
        ("ddpm_unet_pixel", "ddim"),
        ("fm_unet_pixel", "euler"),
        ("ddpm_unet_latent", "ddim"),
        ("ddpm_dit_pixel", "ddim"),
    ):
        for w in grid_ws:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, PILOT_STEPS, w, train_seed))
    extra_steps = tuple(s for s in cfg.step_grid if s != PILOT_STEPS)
    for model, sampler in (("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler")):
        for steps in extra_steps:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, steps, cfg.w_main, train_seed))
    for tau in cfg.tau_grid:
        if tau == cfg.tau_main:
            continue
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cvae_bern_pixel_sigma", "prior", 1, "tau", tau, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cvae_bern_pixel_sigma", "gmm", 1, "tau", cfg.tau_main, train_seed))
    for psi in cfg.psi_grid:
        if psi == cfg.psi_main:
            continue
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cgan_sn_pixel", "direct", 1, "psi", psi, train_seed))
    for train_seed in TRAIN_SEEDS:
        for sampler in ("prior", "gauss", "gmm"):
            cells.append(Cell.of("ae_prior_latent", sampler, 1, "tau", cfg.tau_main, train_seed))

    cells.extend(_phase17_integrator_cells(cfg))
    cells.extend(_phase17_combination_cells(cfg))
    cells.extend(_phase17_midpoint_cells(cfg))
    cells.extend(_phase18_integrator_cells(cfg))
    cells.extend(_phase18_latent_dit_cells(cfg))
    return cells


def _phase17_integrator_cells(cfg: EvalConfig) -> list[Cell]:
    """Phase 17 的 A（plan.md §6）：Flow Matching 權重上的 Heun，以及 w = 1 的對照；不需要任何新的網路。

    Heun 的步數是步數網格各值的一半：每步兩次呼叫，所以每一格的 NFE 與一個既有的 Euler 格位、一個既有的 DDIM 格位相同
    （§4.9 Phase 17 第 1 點）。對照是 NFE 最少的那一點在 w = 1 上的三個取樣器，回答「少步數的差距在沒有引導時還在不在」。
    """
    cells: list[Cell] = []
    heun_steps = tuple(dict.fromkeys(max(steps // 2, 1) for steps in cfg.step_grid))
    for steps in heun_steps:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell("fm_unet_pixel", "heun", steps, cfg.w_main, train_seed))
    fewest = min(cfg.step_grid)
    for model, sampler, steps in (
        ("ddpm_unet_pixel", "ddim", fewest),
        ("fm_unet_pixel", "euler", fewest),
        ("fm_unet_pixel", "heun", max(fewest // 2, 1)),
    ):
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell(model, sampler, steps, 1.0, train_seed))
    return cells


def _phase17_combination_cells(cfg: EvalConfig) -> list[Cell]:
    """Phase 17 的 B（plan.md §6）：三個組合配方各在自己那一族的 50 步確定性取樣器上掃整個 w 網格，三個種子。

    1000 步的取樣器不跑（§4.9 Phase 17 第 2 點）：「每個設定兩個協定取樣器」只管主表的設定，而潛空間 DiT 的前向讓那些格位
    佔掉這一期大半的成本。矩陣只往後附加、權重都留著，之後要補就接在這後面。
    """
    cells: list[Cell] = []
    for model, sampler in (("fm_unet_latent", "euler"), ("ddpm_dit_latent", "ddim"), ("fm_dit_latent", "euler")):
        for w in cfg.w_grid:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, PILOT_STEPS, w, train_seed))
    return cells


def _phase17_midpoint_cells(cfg: EvalConfig) -> list[Cell]:
    """Phase 17 的中點法（plan.md §6）：與 Heun 相同的步數（步數網格的一半）在 `w_main`，加上 NFE 最少的那一點在 w = 1。

    Heun 的格位顯示它最後一步在 t = 1 的修正會在影像裡留下雜訊（CHANGELOG 2026-10-06-02），所以「二階積分器有沒有補上差距」
    要由不碰 t = 1 的中點法來回答；對照的 Euler 與 DDIM 格位與 Heun 用的是同一批。不需要任何新的網路。
    """
    cells: list[Cell] = []
    for steps in tuple(dict.fromkeys(max(steps // 2, 1) for steps in cfg.step_grid)):
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell("fm_unet_pixel", "midpoint", steps, cfg.w_main, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell("fm_unet_pixel", "midpoint", max(min(cfg.step_grid) // 2, 1), 1.0, train_seed))
    return cells


def _phase18_integrator_cells(cfg: EvalConfig) -> list[Cell]:
    """Phase 18 的 A（plan.md §6）：基準（ε）權重上的三個取樣器，33 格；不需要任何新的網路。

    `ddimmid` 與 Phase 17 的中點法同樣的步數（步數網格的一半，每步兩次呼叫），所以每一格的 NFE 與一個既有的 DDIM 格位相同。
    `ddimflow`（一階）與 `midflow`（二階）走 Flow Matching 的訊雜比格點，只做 NFE 最少的兩個點：差異在少步數，
    步數多的格位貴而且彼此收斂（§4.9 Phase 18 第 1 點）。每個取樣器另有 NFE 最少的那一點在 w = 1 的對照。
    連同既有的 `ddim`、`euler`、`midpoint` 格位，網路 × 階數 × 離散化的八個角有六個（§4.7 第 10 項 (a)）。
    """
    model = "ddpm_unet_pixel"
    grid = sorted(cfg.step_grid)
    half = tuple(dict.fromkeys(max(steps // 2, 1) for steps in grid))
    first_order = tuple(grid[:2])
    second_order = tuple(dict.fromkeys(max(steps // 2, 1) for steps in first_order))
    cells: list[Cell] = []
    for sampler, step_values in (("ddimmid", half), ("ddimflow", first_order), ("midflow", second_order)):
        for steps in step_values:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, steps, cfg.w_main, train_seed))
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell(model, sampler, step_values[0], 1.0, train_seed))
    return cells


def _phase18_latent_dit_cells(cfg: EvalConfig) -> list[Cell]:
    """Phase 18 的 B（plan.md §6）：潛空間 DiT 的兩個對照，22 格。

    預算探針只有種子 0（先導的先例）：兩個續訓的網路各在 DDIM-50 的 w = 1 與 `w_main`，4 格。
    `ddpm_dit_latent_p2` 三個種子、整個 w 網格，18 格——與 Phase 17 的 `ddpm_dit_latent` 同樣的格位，才能逐點比。
    """
    cells: list[Cell] = []
    for model in ("ddpm_unet_latent_b8", "ddpm_dit_latent_b8"):
        for w in (1.0, cfg.w_main):
            cells.append(Cell(model, "ddim", PILOT_STEPS, w, TRAIN_SEEDS[0]))
    for w in cfg.w_grid:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell("ddpm_dit_latent_p2", "ddim", PILOT_STEPS, w, train_seed))
    return cells


def build_main_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """回傳 §6 的全部格位，順序固定：Phase 8 之前的七族 108 格在前，Phase 8 的五族接在後面，Phase 9 的 C-link 種子 1、2 在最後。

    前 147 個位置永遠不變（測試釘住它們的 id），新的格位只能往後附加。
    不看工作目錄的資料集：先導表外推「三種子的研究」要多少 GPU-小時時，要的正是這個矩陣的組成（plan.md §4.7 第 7 項）。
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

    # Phase 8（§6）：E 的 τ 掃描、E 的 GMM 先驗、F 的 ψ 掃描、F0、C-link。
    for tau in cfg.tau_grid:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cvae_bern_pixel", "prior", 1, "tau", tau, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cvae_bern_pixel", "gmm", 1, "tau", cfg.tau_main, train_seed))
    for psi in cfg.psi_grid:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cgan_sn_pixel", "direct", 1, "psi", psi, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cgan_mlp2014_pixel", "direct", 1, "psi", cfg.psi_main, train_seed))
    for sampler in ("prior", "gauss", "gmm"):
        cells.append(Cell.of("ae_prior_latent", sampler, 1, "tau", cfg.tau_main, 0))
    # Phase 9：C-link 補種子 1、2，接在第 147 格之後，前 147 個 id 與位置都不動。
    for train_seed in TRAIN_SEEDS[1:]:
        for sampler in ("prior", "gauss", "gmm"):
            cells.append(Cell.of("ae_prior_latent", sampler, 1, "tau", cfg.tau_main, train_seed))
    return cells


def build_ablation_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """§6 的 72 個消融格位：每個變體在旋鈕主值與一個銳利化點各一格；E-lik 的五列則是 τ = 1 的 prior 與 gmm、三個種子各一格，C-cov 三個種子，F0 系只在主值。

    它們寫到 `results/phase8/ablation/`，不進主表、F1 到 F10 與等效 w 表。
    CIFAR-10 沒有消融格位（plan.md §6），在三個 CIFAR-10 的執行目錄裡都回傳空清單。
    """
    if dataset_name() == "cifar10":
        return []
    cfg = evaluation if evaluation is not None else default_profile().evaluation
    taus = (cfg.tau_main, cfg.ablation_tau)
    psis = (cfg.psi_main, cfg.ablation_psi)

    cells: list[Cell] = []
    e_variants = [name for name, v in VARIANTS.items() if v.base == "cvae_bern_pixel" and v.trained]
    for name in e_variants:
        if name in E_LIK_VARIANTS:
            # E-lik：同一個解碼器換先驗——τ = 1 的 prior 與 gmm，三個種子各一格（§6；種子 1、2 是 Phase 9 補的）
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell.of(name, "prior", 1, "tau", cfg.tau_main, train_seed))
                cells.append(Cell.of(name, "gmm", 1, "tau", cfg.tau_main, train_seed))
            continue
        for tau in taus:
            cells.append(Cell.of(name, "prior", 1, "tau", tau, 0))
    # E-gate：K = 1 的全共變異高斯（`gauss`）與 K = 30 的 GMM，都在基底的 checkpoint 上
    cells.append(Cell.of("cvae_bern_pixel", "gauss", 1, "tau", cfg.tau_main, 0))
    cells.append(Cell.of("cvae_bern_pixel_gmm30", "gmm", 1, "tau", cfg.tau_main, 0))
    # C-cov：C-link 的 K = 1 對角 GMM，對照主矩陣的 gauss（全共變異）與 gmm（K = 10 對角）；三個種子（Phase 9 補 1、2）
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("ae_prior_latent_k1", "gmm", 1, "tau", cfg.tau_main, train_seed))
    # F-ema 三種子：主張是離散
    for train_seed in TRAIN_SEEDS:
        for psi in psis:
            cells.append(Cell.of("cgan_sn_pixel_noema", "direct", 1, "psi", psi, train_seed))
    f_variants = [
        name for name, v in VARIANTS.items()
        if v.base == "cgan_sn_pixel" and name != "cgan_sn_pixel_noema"
    ]
    for name in f_variants:
        for psi in psis:
            cells.append(Cell.of(name, "direct", 1, "psi", psi, 0))
    f0_variants = [name for name, v in VARIANTS.items() if v.base == "cgan_mlp2014_pixel"]
    for name in f0_variants:
        cells.append(Cell.of(name, "direct", 1, "psi", cfg.psi_main, 0))
    return cells


# Phase 11 的先導（plan.md §6）：四個擴散設定共用的步數與兩個 guidance 權重（恆等值與主值）。
PILOT_STEPS = 50


def build_pilot_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """先導目錄的 22 個格位（plan.md §6）：Phase 11 的 20 格，加上 Phase 12 任務 3(c) 的 DiT 4× 探針兩格；訓練種子 0，順序固定。

    四個擴散設定都用 50 步的確定性取樣器（基準、潛空間、DiT 的權重走 DDIM，Flow Matching 走 Euler），在 w = 1 與 w_main；
    E 是高斯似然的 `cvae_bern_pixel_sigma`（prior 與 gmm，τ_main）；F 在 ψ_main；C-link 三個先驗；最後是預算探針的四個網路
    （Phase 11 的三個與 Phase 12 加的 `ddpm_dit_pixel_b4`）。
    """
    cfg = evaluation if evaluation is not None else get_profile(False).evaluation
    w_values = (1.0, cfg.w_main)
    cells: list[Cell] = []
    for model, sampler in (
        ("ddpm_unet_pixel", "ddim"),
        ("fm_unet_pixel", "euler"),
        ("ddpm_unet_latent", "ddim"),
        ("ddpm_dit_pixel", "ddim"),
    ):
        for w in w_values:
            cells.append(Cell(model, sampler, PILOT_STEPS, w, 0))
    cells.append(Cell.of("cvae_bern_pixel_sigma", "prior", 1, "tau", cfg.tau_main, 0))
    cells.append(Cell.of("cvae_bern_pixel_sigma", "gmm", 1, "tau", cfg.tau_main, 0))
    cells.append(Cell.of("cgan_sn_pixel", "direct", 1, "psi", cfg.psi_main, 0))
    for sampler in ("prior", "gauss", "gmm"):
        cells.append(Cell.of("ae_prior_latent", sampler, 1, "tau", cfg.tau_main, 0))
    # 預算探針：Phase 11 的三個，加 Phase 12 任務 3(c) 的 `ddpm_dit_pixel_b4`（先導目錄的側面量測）。
    for model in PILOT_VARIANTS:
        for w in w_values:
            cells.append(Cell(model, "ddim", PILOT_STEPS, w, 0))
    return cells


def build_cifar10_study_matrix(evaluation: EvalConfig | None = None) -> list[Cell]:
    """Phase 12 的 150 格（plan.md §6），三個訓練種子，寫到 `runs/cifar10_b2/results/cells/`。

    與 MNIST 主矩陣的差別只有取樣器協定（§4.9 Phase 12 第 1 點）：w 網格走 50 步的確定性取樣器
    （基準、潛空間、DiT 的權重用 DDIM，Flow Matching 用 Euler），祖先取樣 1000 步只在 w = 1 與 w_main
    ——軸向 A（同一組權重上 DDIM 對祖先取樣）就靠那兩個點。F0 不建。

    順序固定：三個祖先取樣族、四個 w 網格族、兩個步數族，然後 E、F、C-link。
    範圍檢查（任務 5）的 24 格是四個 w 網格族在 w = 1 與 w_main 的那些，用 `run_matrix.py --filter` 先跑。
    """
    cfg = evaluation if evaluation is not None else get_profile(False).evaluation
    ancestral_ws = (1.0, cfg.w_main)
    extra_steps = tuple(s for s in cfg.step_grid if s != PILOT_STEPS)
    cells: list[Cell] = []
    for model in ("ddpm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel"):
        for w in ancestral_ws:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, "ancestral", cfg.ancestral_steps, w, train_seed))
    for model, sampler in (
        ("ddpm_unet_pixel", "ddim"),
        ("fm_unet_pixel", "euler"),
        ("ddpm_unet_latent", "ddim"),
        ("ddpm_dit_pixel", "ddim"),
    ):
        for w in cfg.w_grid:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, PILOT_STEPS, w, train_seed))
    for model, sampler in (("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler")):
        for steps in extra_steps:
            for train_seed in TRAIN_SEEDS:
                cells.append(Cell(model, sampler, steps, cfg.w_main, train_seed))
    for tau in cfg.tau_grid:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cvae_bern_pixel_sigma", "prior", 1, "tau", tau, train_seed))
    for train_seed in TRAIN_SEEDS:
        cells.append(Cell.of("cvae_bern_pixel_sigma", "gmm", 1, "tau", cfg.tau_main, train_seed))
    for psi in cfg.psi_grid:
        for train_seed in TRAIN_SEEDS:
            cells.append(Cell.of("cgan_sn_pixel", "direct", 1, "psi", psi, train_seed))
    for train_seed in TRAIN_SEEDS:
        for sampler in ("prior", "gauss", "gmm"):
            cells.append(Cell.of("ae_prior_latent", sampler, 1, "tau", cfg.tau_main, train_seed))
    return cells


def cifar10_range_check_cells(evaluation: EvalConfig | None = None) -> list[Cell]:
    """Phase 12 任務 5 的 24 格：四個 w 網格族在 w = 1 與 w_main。先跑它們才知道三種子的全距與 MRD。"""
    cfg = evaluation if evaluation is not None else get_profile(False).evaluation
    targets = {1.0, cfg.w_main}
    return [
        cell for cell in build_cifar10_study_matrix(cfg)
        if cell.sampler in ("ddim", "euler") and cell.steps == PILOT_STEPS and cell.value in targets
    ]


__all__ = [
    "ALL_VARIANTS",
    "AXIS_BY_MODEL_SAMPLER",
    "DIFFUSION_MODELS",
    "DIFFUSION_SAMPLERS",
    "E_LIK_VARIANTS",
    "KNOBS",
    "COMBINATION_AXIS_BY_MODEL_SAMPLER",
    "COMBINATION_MODELS",
    "KNOB_BY_SAMPLER",
    "MODEL_CALLS_PER_STEP",
    "MODELS",
    "ONE_SHOT_SAMPLERS",
    "PHASE8_MODELS",
    "PILOT_STEPS",
    "PILOT_VARIANTS",
    "PRIMARY_VARIANTS",
    "SAMPLERS",
    "TRAIN_SEEDS",
    "VARIANTS",
    "Cell",
    "Variant",
    "ae_scale_seed",
    "axis_of",
    "base_model",
    "build_ablation_matrix",
    "build_cifar10_study_matrix",
    "build_main_matrix",
    "build_matrix",
    "build_pilot_matrix",
    "cell_knob",
    "cifar10_range_check_cells",
    "fit_seed",
    "format_knob_value",
    "format_w",
    "gen_seed",
    "known_models",
    "main_knob_value",
    "make_cell_id",
    "UNSHARPENED_KNOB_VALUE",
    "unsharpened_knob_value",
    "memorization_split_seed",
    "parse_cell_id",
    "real_ceiling_subset_seed",
    "real_ceiling_tstr_seed",
    "tstr_seed",
]
