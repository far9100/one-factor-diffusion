# 全專案的設定值。plan.md §4 的數字原則上只在這裡定義，其他模組讀這裡；少數協定常數住在用到它的模組（穩健性空間、訓練成本量測、閘門 G-E(ii)）。
"""模型、訓練與評估的設定、smoke profile，以及執行目錄的標記與 CIFAR-10 三個目錄的 profile。

為什麼集中在一個檔案：plan.md §4.9 把一批數值標為 protocol constant，只有作者能改。
如果同一個常數散落在多處，改一處而漏掉另一處就會產生無法追溯的結果。這裡讓每個常數
只有一個定義點，`utils.metadata_block()` 再把整份設定寫進每個結果 JSON，
使任何一個數字都能回推到產生它的參數（§2.3 第 1 條）。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path


# --------------------------------------------------------------------------------------
# 資料集（§4.1；Phase 11 加 CIFAR-10）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    """資料集的名字、形狀與切分大小（§4.1）。

    網路各自的設定仍然帶自己的通道數與邊長（它們只看自己的設定就能建出來）；這一份是資料集的定義，
    `cifar10_profile()` 讓兩邊一致，測試檢查它們沒有分岔。寫進每份紀錄的 `metadata.config`，
    所以一個數字屬於哪個資料集可以從它自己的 JSON 讀出來。
    """

    name: str = "mnist"
    channels: int = 1
    image_size: int = 28
    train_size: int = 60_000
    test_size: int = 10_000
    num_classes: int = 10

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return (self.channels, self.image_size, self.image_size)


CIFAR10_DATA = DataConfig(name="cifar10", channels=3, image_size=32, train_size=50_000, test_size=10_000)


# 工作目錄裡的這個檔案決定資料集（plan.md §3.2）。倉庫根目錄沒有它，就是 MNIST。
# 程式的輸出路徑（results/、checkpoints/、generated/、figures/、data/）全都相對於工作目錄，
# 所以「在標記了 CIFAR-10 的目錄裡執行」本身就把兩個資料集的紀錄分開，而不必改任何一個目錄常數。
DATASET_MARKER = "dataset.json"
# 設了這個環境變數時，它必須與工作目錄的資料集相同：在錯的目錄裡跑 CIFAR-10 的指令會直接失敗，
# 而不是靜默地讀 MNIST、覆寫 MNIST 的訓練摘要與參考值。
DATASET_ENV = "GENLAB_DATASET"
DATASETS = ("mnist", "cifar10")
# Phase 12（plan.md §3.2、§4.9）：同一個資料集可以有兩個執行目錄——先導（1× 預算）與研究（2×）。
# 標記檔多帶這兩個欄位，因為 **cell id 不帶預算**：兩期在同一個目錄裡會有 14 個同名的格位，
# 而 §2.4 第 3 條是「已有 JSON 就跳過」，於是 2× 的主表會安靜地沿用 1× 的格位。
# Phase 13 再加第三個：`primary` 是「CIFAR-10 當主資料集」的目錄，它的預算與 judge 都與 Phase 12 不同，
# 格位不能與 `main` 混（同樣是因為 cell id 不帶預算，也不帶 judge）。
STUDIES = ("pilot", "main", "primary")


@dataclass(frozen=True)
class RunMarker:
    """工作目錄的標記：資料集、study 與預算倍數。沒有標記檔就是 MNIST 的預設值。"""

    dataset: str = "mnist"
    study: str = "pilot"
    budget_multiplier: int = 1
    # Phase 12 §4.9 第 4 點：軸向 C 的潛碼通道數由執行目錄決定（先導是 4，研究依前置量測 2(b) 決定）。
    # None 代表用 `AEConfig` 的預設值。
    ae_z_channels: int | None = None


def run_marker() -> RunMarker:
    """讀工作目錄的 `dataset.json`；沒有就是 MNIST。`GENLAB_DATASET` 設了就必須與 `dataset` 相符。"""
    marker = Path(DATASET_MARKER)
    values = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    name = values.get("dataset", "mnist")
    if name not in DATASETS:
        raise ValueError(f"{marker.resolve()} 指定的資料集 {name!r} 不在 {DATASETS} 之內")
    study = values.get("study", "pilot")
    if study not in STUDIES:
        raise ValueError(f"{marker.resolve()} 指定的 study {study!r} 不在 {STUDIES} 之內")
    multiplier = values.get("budget_multiplier", 1)
    if not isinstance(multiplier, int) or isinstance(multiplier, bool) or multiplier < 1:
        raise ValueError(f"{marker.resolve()} 的 budget_multiplier 必須是正整數，收到 {multiplier!r}")
    z_channels = values.get("ae_z_channels")
    if z_channels is not None and (not isinstance(z_channels, int) or isinstance(z_channels, bool) or z_channels < 1):
        raise ValueError(f"{marker.resolve()} 的 ae_z_channels 必須是正整數或不寫，收到 {z_channels!r}")
    expected = os.environ.get(DATASET_ENV)
    if expected is not None and expected != name:
        raise RuntimeError(
            f"環境變數 {DATASET_ENV}={expected!r}，但工作目錄 {Path.cwd()} 的資料集是 {name!r}"
            f"（{'依 ' + DATASET_MARKER if marker.exists() else '沒有 ' + DATASET_MARKER + '，所以是 MNIST'}）；"
            "請切換到該資料集的執行目錄（plan.md §3.2）"
        )
    return RunMarker(name, study, multiplier, z_channels)


def dataset_name() -> str:
    """工作目錄的資料集：有 `dataset.json` 就讀它，沒有就是 MNIST；`GENLAB_DATASET` 設了就必須相符。"""
    return run_marker().dataset


def data_config() -> DataConfig:
    """工作目錄的資料集定義。`data.Split` 的形狀檢查與 `data.load_split` 問它，不必建一整份 profile。"""
    return CIFAR10_DATA if dataset_name() == "cifar10" else DataConfig()


# --------------------------------------------------------------------------------------
# 雜訊排程（§4.3）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleConfig:
    """線性 β 排程。

    協定是 T = 1000、β 從 1e-4 線性到 0.02。當 T 偏離 1000（只有 smoke profile 會）時，
    端點必須等比縮放，否則前向過程到不了雜訊：T = 50 而端點不變時 Σβ 只有 0.5，
    ᾱ_T ≈ 0.60、√ᾱ_T ≈ 0.78，x_T 還留著大部分訊號。那樣的話反向過程從 N(0, I) 起跑
    與訓練邊際嚴重不匹配，而且 1/√ᾱ_t 最大只到 1.3（協定值是 158），
    連排程索引寫反這種錯誤都會通過測試。
    """

    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # β_t 必須嚴格小於 1，否則 α_t = 1 − β_t ≤ 0，ᾱ 的連乘會變號，
    # √ᾱ_t 就成了 NaN——而且不會有任何錯誤訊息，只會讓所有樣本變成 NaN。
    MAX_BETA: float = 0.999

    @classmethod
    def for_timesteps(cls, num_timesteps: int) -> "ScheduleConfig":
        """依 §4.3 的規則，把端點按 1000 / T 縮放。

        縮放的目的是保住 Σβ（也就是保住 ᾱ_T 的量級）。但當 T 小到一定程度，
        0.02 · (1000/T) 會超過 1：T = 20 時剛好是 1.0，T = 10 時是 2.0。
        所以這裡把上端夾在 0.999。被夾住時 Σβ 會小於協定值，
        `NoiseSchedule` 仍會檢查 ᾱ_T 是否夠小，真的不夠就報錯而不是靜默地錯。
        """
        if num_timesteps < 1:
            raise ValueError(f"時間步數必須為正，收到 {num_timesteps}")
        scale = 1000.0 / float(num_timesteps)
        return cls(
            num_timesteps=num_timesteps,
            beta_start=min(1e-4 * scale, cls.MAX_BETA),
            beta_end=min(0.02 * scale, cls.MAX_BETA),
        )


# --------------------------------------------------------------------------------------
# 網路（§4.4）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UNetConfig:
    """基準 U-Net，也用於軸向 A、B、C。

    `attention_levels` 是「第二層」（索引 1）與瓶頸，照 §4.4。
    上下行每層各兩個 residual block：下行每層推兩個 skip、上行每層消耗兩個，
    收支剛好平衡，initial conv 的輸出不當 skip。這是 §4.4「每層兩個 residual block」
    最直接的讀法，也讓 skip 的記帳沒有特例。

    同一個類別要同時吃像素與潛空間的形狀（MNIST 是 28×28 與 7×7，CIFAR-10 是 32×32 與 8×8），所以上採樣是插值到對應 skip 的
    空間大小，而不是固定放大兩倍：MNIST 的 28→14→7 與 7→4→2 都能還原回去。
    """

    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    num_groups: int = 8
    attention_levels: tuple[int, ...] = (1,)
    attention_in_bottleneck: bool = True
    num_heads: int = 4
    time_embed_dim: int = 256
    num_classes: int = 10  # 加上 null token 共 11 個嵌入項（§4.2）


@dataclass(frozen=True)
class DiTConfig:
    """軸向 D 的 Transformer 骨幹。

    這裡的 N 是 §5 Phase 5 任務 2 選出來的：d、heads、p 固定，掃 N 直到參數量落在
    實測 U-Net 的 ±10% 內。每個 block 的參數量是固定的（約 18·d²），所以 N 與參數量
    成一條直線，是最直接的調節旋鈕。候選清單、各自的參數量與 FLOPs、以及選中的理由
    都記在 `results/reference/dit_matching.json`，由 `model_report.py --match-unet` 產生。
    """

    image_size: int = 28
    in_channels: int = 1
    patch_size: int = 2
    hidden_size: int = 256
    num_heads: int = 4
    depth: int = 10
    mlp_ratio: float = 4.0
    time_embed_dim: int = 256
    num_classes: int = 10


@dataclass(frozen=True)
class AEConfig:
    """軸向 C 第一階段的 KL 正規化自編碼器。

    β_kl = 1e-4 對上「在每個像素上加總」的重建 MSE（MNIST 是 784 項），等於讓重建項主導，
    這正是 LDM 的作法：潛空間要好解碼，不必真的接近標準常態，
    分布的尺度改由 `scale_factor` 事後校正。
    解碼器最後一層是線性的（不接 tanh），因為目標本來就落在 [-1, 1]，MSE 直接比對即可。
    """

    in_channels: int = 1
    image_size: int = 28  # 兩次 stride-2：潛碼的邊長是它的四分之一（28 → 7、32 → 8）
    channels: tuple[int, ...] = (32, 64, 128)
    z_channels: int = 4
    beta_kl: float = 1e-4
    num_groups: int = 8


@dataclass(frozen=True)
class ClassifierConfig:
    """judge，同時是 TSTR／TRTS 的分類器與 FD／PRDC 的特徵空間。

    只在前兩個 block 之後做 max-pool（MNIST 是 28 → 14 → 7，CIFAR-10 是 32 → 16 → 8），第三個 block 不再 pool。
    在 MNIST 上若三個 block 都 pool 會得到 3×3，接著 adaptive pool 到 4×4 就變成上採樣：
    不增加任何資訊，卻讓這個 256 維空間實際是從 3×3 導出的——而每個矩陣每一格的
    FD 與 PRDC 都活在這個空間裡。
    """

    in_channels: int = 1
    channels: tuple[int, ...] = (32, 64, 128)
    pool_after: tuple[bool, ...] = (True, True, False)
    adaptive_size: int = 4
    feature_dim: int = 256
    dropout: float = 0.5
    num_classes: int = 10


# --------------------------------------------------------------------------------------
# 訓練（§4.5）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """四個擴散網路共用的訓練預算（protocol constant）。

    四個模型完全同一份配方，沒有任何逐模型調參——這是單一變因設計的前提：
    軸向之間的差異必須來自被替換的那一個變因，不能來自誰調得比較久。
    取樣與評估一律用 EMA 權重。
    """

    batch_size: int = 128
    epochs: int = 40
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    # None 代表不裁剪。四個擴散網路一律裁 1.0；設定 E 的 VAE 把它設成 None（§4.5）：
    # 負 ELBO 是 784 個像素項的加總、量級約 100 nats，裁到 1.0 會讓幾乎每一步都被裁，
    # Adam 就變成了正規化梯度下降。
    grad_clip: float | None = 1.0
    ema_decay: float = 0.999
    p_uncond: float = 0.1  # 訓練時逐樣本獨立把標籤換成 null token 的機率（§4.2）
    drop_last: bool = True
    train_images: int | None = None  # None 代表用完整的訓練集（MNIST 60,000 張、CIFAR-10 50,000 張）


@dataclass(frozen=True)
class AETrainConfig:
    """自編碼器的訓練配方。不用 EMA；訓練時間單獨計入軸向 C。

    `enforce_gate`：重建閘門（§5 Phase 3 任務 2）沒過時腳本以非零結束。Phase 11 的先導把它關掉，
    閘門的數字照樣寫進訓練摘要，由作者判定（plan.md §4.7 第 7 項）。

    兩個門檻（pp）本來寫死在 `train_ae.py` 裡，Phase 13 搬到這裡：MNIST 的 1.0／0.5 是為「讀真實影像有 99 %
    的 judge」寫的，CIFAR-10 的 judge 只有約 0.82，judge 那一項帶著 judge 自己的誤差（§4.9 Phase 13 第 3 點）。
    `gate_judge_enforced` 因此可以單獨關掉：TSTR 那一項照擋，judge 那一項只記錄。

    `grad_clip`：`None` 是既有行為（不裁剪），MNIST 與 Phase 11／12 的紀錄都是這樣訓練的。Phase 13 的第一次
    執行在第 26 個 epoch 發散（損失 5.78 → 1.5e13、KL 3,385 → 17,070，重建 TSTR 掉到 0.3724），而 Phase 12
    的同一份配方在第 22 個 epoch 也爆過一次（87.26）只是回復了——差別只有 GPU 的非確定性。擴散網路一直都用
    `TrainConfig.grad_clip = 1.0`，自編碼器沒有裁剪是不一致而不是設計，所以 Phase 13 的 profile 補上同一個值
    （作者 2026-09-22 核准）。目標函式（β_kl）、學習率與 epoch 數都不動。
    """

    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    enforce_gate: bool = True
    gate_tstr_pp: float = 1.0
    gate_judge_pp: float = 0.5
    gate_judge_enforced: bool = True
    grad_clip: float | None = None


@dataclass(frozen=True)
class JudgeConfig:
    """judge 的訓練配方。種子固定 12345（§4.8）。"""

    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-3
    cosine_decay: bool = True
    seed: int = 12345
    min_test_accuracy: float = 0.99
    enforce_min_accuracy: bool = True  # smoke 會關掉：2 個 epoch 打不到 99%


# --------------------------------------------------------------------------------------
# Phase 8：設定 E（VAE）、設定 F 與 F0（GAN）、似然估計、事後密度（§4.4、§4.5、§4.9）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VAEConfig:
    """設定 E 的類別條件卷積 VAE（plan.md §4.4）。

    M2 式的條件：標籤以 10 個 one-hot 常數通道進編碼器、以 10 維嵌入接在 z 後面進解碼器。
    `likelihood` 是解碼器的似然、`data` 是似然看到的資料表示法，兩者成對：
    主設定是 `bernoulli` 配 `binarise`（每批動態二值化，Burda et al. 2016）；消融 E-lik 是
    `cb`（continuous Bernoulli）配 `grey`（原始灰階；2026-09-14 之前的主設定，似然在恰為 0 的像素上無上界）、
    `cb` 配 `dequantise`（整數像素加 U[0, 1) 再除以 256，Theis et al. 2016 §3.1）、
    `cb` 配 `warp`（f_γ(x) = γ + (1 − 2γ)x，Loaiza-Ganem & Cunningham 2019 §5.2；樣本以 f_γ⁻¹ 映回）、
    `gaussian` 配 `grey`（一個全域可學的 σ，Rybkin et al. 2021）。每個變體只換這一對。
    """

    in_channels: int = 1
    image_size: int = 28  # 編碼器兩次 stride-2、解碼器從四分之一邊長放大回來（Phase 11 的 CIFAR-10 是 32）
    d_z: int = 20
    encoder_channels: tuple[int, ...] = (32, 64, 128)
    fc_dim: int = 256
    decoder_channels: tuple[int, ...] = (64, 32)
    beta: float = 1.0
    likelihood: str = "bernoulli"  # bernoulli | cb | gaussian
    data: str = "binarise"  # binarise | grey | dequantise | warp
    warp_gamma: float = 0.1
    num_classes: int = 10
    num_groups: int = 8


@dataclass(frozen=True)
class GANConfig:
    """設定 F（`architecture = "dcgan"`）與診斷 F0（`architecture = "mlp2014"`）共用的設定。

    兩者走同一個訓練迴圈（`training_gan.py`），差別全部在這份設定裡：
    F 是 DCGAN 尺度的卷積 G／D、spectral norm、hinge、投影式條件、Adam(2e-4, (0, 0.9))、
    n_dis = 2、G-EMA 0.999；F0 是 Mirza & Osindero 2014 的 MLP、maxout、dropout、
    非飽和損失、SGD 加動量與指數衰減的學習率、k = 1、batch 100、無 EMA。
    F0 專用的欄位（`mlp_*`、`maxout_*`、`lr_decay`、`momentum_*`）對 F 沒有作用。

    預算以 G 的更新數計，與其他網路的參數更新數相同（預設值是 MNIST 的 18,720）；一個 epoch 是
    `budget_updates // epochs` 次 G 更新（MNIST 是 468，CIFAR-10 是 390），n_dis = 2 時恰好是兩遍資料（§4.5）。
    `ema_decay = 0` 代表不用 EMA。`standing_stats_batches` 是訓練結束後重算 EMA
    生成器的 BatchNorm 統計量所用的批數（§4.4）；0 代表不重算（F0 沒有 BatchNorm）。
    """

    architecture: str = "dcgan"
    in_channels: int = 1
    image_size: int = 28  # 生成器從四分之一邊長起、判別器兩次 stride-2（Phase 11 的 CIFAR-10 是 32）
    z_dim: int = 128
    z_distribution: str = "normal"  # normal | uniform（F0 的 U[-1, 1]）
    generator_channels: tuple[int, ...] = (256, 128, 64)
    discriminator_channels: tuple[int, ...] = (64, 128, 256)
    conditioning: str = "projection"  # projection | concat
    spectral_norm: bool = True
    leaky_slope: float = 0.1
    init_std: float | None = 0.02  # None 用 PyTorch 的預設初始化（F0）
    # F0 的 MLP 尺寸（Mirza & Osindero 2014 §4.1）
    mlp_hidden_z: int = 200
    mlp_hidden_y: int = 1000
    mlp_hidden_joint: int = 1200
    maxout_x: tuple[int, int] = (240, 5)
    maxout_y: tuple[int, int] = (50, 5)
    maxout_joint: tuple[int, int] = (240, 4)
    dropout: float = 0.0
    # 損失與正則
    loss: str = "hinge"  # hinge | ns | minimax（minimax 只換 G 的損失）
    r1_gamma: float = 0.0
    orthogonal_beta: float = 0.0
    # 優化
    optimizer: str = "adam"  # adam | sgd
    lr: float = 2e-4
    betas: tuple[float, float] = (0.0, 0.9)
    lr_decay: float = 1.0  # 第 t 步的學習率是 max(lr · lr_decay^(−t), lr_min)
    lr_min: float = 0.0
    momentum_start: float = 0.5
    momentum_end: float = 0.7
    n_dis: int = 2
    batch_size: int = 128
    budget_updates: int = 18720
    epochs: int = 40
    ema_decay: float = 0.999
    standing_stats_batches: int = 100
    fd_probe_samples: int = 2000
    num_classes: int = 10


def gan2014_config() -> GANConfig:
    """診斷 F0 的預設：Goodfellow 2014 §5 加 Mirza & Osindero 2014 §4.1。"""
    return GANConfig(
        architecture="mlp2014",
        z_dim=100,
        z_distribution="uniform",
        conditioning="concat",
        spectral_norm=False,
        init_std=None,
        dropout=0.5,
        loss="ns",
        optimizer="sgd",
        lr=0.1,
        lr_decay=1.00004,
        lr_min=1e-6,
        n_dis=1,
        batch_size=100,
        ema_decay=0.0,
        standing_stats_batches=0,
    )


@dataclass(frozen=True)
class LikelihoodConfig:
    """VAE 的測試集似然（§4.8 的 `vae_likelihood`）。

    IWAE 含 10 類邊際化是 10⁸ 次解碼器前向；分塊是「類別在外、每塊 `chunk_images` 張
    × `chunk_samples` 個重要性樣本」，每塊 5,000 次前向、約 0.75 GB 的啟動值。
    """

    iwae_k: int = 1000
    chunk_images: int = 50
    chunk_samples: int = 100


@dataclass(frozen=True)
class GMMConfig:
    """`gmm` 取樣器的事後密度（Ghosh et al. 2020）：每類一個對角 GMM，EM 擬合於後驗均值。"""

    components: int = 10
    em_steps: int = 100
    variance_floor: float = 1e-4
    ridge: float = 1e-6  # `gauss` 取樣器的全共變異高斯加的 ridge


# --------------------------------------------------------------------------------------
# 取樣與評估（§4.6、§4.7）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    """生成與評估的協定常數。

    `generation_batch` 預設 250（plan.md 的第一版寫 1000，Phase 9 已把 §3.1 與 §4.6 改成 250）。原本的理由是記憶體：
    §2.1 禁用 `F.scaled_dot_product_attention`，注意力分數矩陣要顯式生成，
    在 14×14 那一層形狀是 (B·heads, 196, 196)，有 guidance 時等效批次翻倍。

    RTX 5070 上的實測（基準 U-Net、祖先取樣、w = 2）證實了記憶體的估計，
    也給出一個沒預期到的結論——大批次反而更慢：

        batch 250  （等效  500）  peak 1.37 GiB   0.4945 ms/張/步
        batch 500  （等效 1000）  peak 2.69 GiB   0.5036 ms/張/步
        batch 1000 （等效 2000）  peak 5.31 GiB   0.5946 ms/張/步

    GPU 在 batch 250 就已經飽和，再放大只是讓 5.3 GB 的分數矩陣拖垮記憶體頻寬，
    每張影像反而多花 20% 的時間。所以 250 不是只為了安全而做的妥協，
    它在這台機器上就是最快的設定。§4.6 本來就允許減半並把實際批次記進 metadata。
    """

    images_per_class: int = 1000
    generation_batch: int = 250

    # TSTR：對每個 cell 從頭訓練一個新的分類器（§4.7 第 1 項）
    tstr_epochs: int = 20
    tstr_lr: float = 1e-3
    tstr_batch_size: int = 64
    tstr_cosine_decay: bool = True

    # 特徵空間指標（§4.7 第 3 項）
    prdc_k: int = 5
    fd_ridge: float = 1e-6

    # 記憶化檢查（§4.7 第 4 項）：門檻在測試集的一半上校準，null rate 在另一半上量測。
    # 兩者用同一批影像的話，null 依定義恰好是 1%，單元測試與 sanity 數字都不可能失敗。
    mem_percentile: float = 1.0
    mem_calibration_split: float = 0.5

    # 記憶化距離直方圖的分箱（plan.md §4.8）。邊界定在這裡一次，之後不再更動：
    # 換了邊界，跨格位的直方圖就不能再互相比較。
    #
    # 這是 MNIST 的上界（CIFAR-10 的依 §4.7 第 7 項的規則另訂為 `CIFAR10_MEM_HIST_MAX` = 16.0）。
    # 取 8 而不是 16，是量過真實資料的結果：測試集對訓練集的最近鄰 L2
    # （[0,1] 尺度）落在 0.83 到 8.20，τ_mem（第 1 百分位）約 1.26。
    # 0 到 16 會讓 64 個箱子有 35 個永遠是空的，校準區只剩約 5 個箱子；
    # 0 到 8 用到 55 個，把解析度放在真正要看的地方。
    # 超過上界的落進最後一個箱子——會落在那裡的輸出根本不像數字
    # （純雜訊約 15、全白約 21），那本來就由 valid、max_abs 與 min_dist 抓。
    mem_hist_bins: int = 64
    mem_hist_max: float = 8.0

    # guidance 與步數網格（§4.7 結尾）
    w_grid: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
    w_main: float = 2.0
    step_grid: tuple[int, ...] = (10, 20, 50, 100)
    ancestral_steps: int = 1000

    # Phase 8 的銳利化旋鈕（§4.2、§4.7 結尾）：VAE 的先驗溫度 τ、GAN 的截斷閾值 ψ。
    # ψ = ∞ 是不截斷；JSON 沒有無限大，`to_plain` 會把它寫成字串 "inf"，
    # cell id 裡則印成 `psiinf`。
    tau_grid: tuple[float, ...] = (0.5, 0.7, 0.85, 1.0, 1.2)
    tau_main: float = 1.0
    psi_grid: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, math.inf)
    psi_main: float = math.inf
    # 消融格位只在主值加一個銳利化點評估（§6）。
    ablation_tau: float = 0.7
    ablation_psi: float = 1.0


@dataclass(frozen=True)
class FigureConfig:
    """圖表的常數（plan.md §4.10 規則 3、§2 的 V9）。

    這些不是評估協定的一部分——換掉它們不會動到任何一個指標，只會換掉圖長什麼樣子。
    分開放是為了讓「哪些數字改了會讓結果失效」一眼看得出來。

    `snapshot_epochs` 是訓練途中取樣的 epoch（V9）。鉤子不得干擾它所觀察的訓練：
    用自己的 generator、前後存還全域 RNG 狀態、不計入 train_seconds。
    否則 §4.5 的「全部由訓練種子決定」會安靜失效，三個種子也不再可比。
    """

    # ε 模型的視覺化取樣器固定 DDIM-50（Flow Matching 用 Euler-50），
    # 除非那張圖本身就是在講取樣器（V5、V6）。
    vis_steps: int = 50
    vis_w: float = 2.0
    snapshot_epochs: tuple[int, ...] = (1, 2, 5, 10, 20, 40)


@dataclass(frozen=True)
class PilotConfig:
    """Phase 11 先導的協定常數（plan.md §4.7 第 7 項、§4.9；作者 2026-09-16 的決定）。

    繼續到三種子研究的第一條件：四個擴散設定的 TSTR 全距（在 w = 1 或 w = 2）至少 `tstr_range_pp` 個百分點，
    而且至少是真實天花板 std 的 `tstr_range_ceiling_std_multiple` 倍——後者防的是「全距看起來夠大，其實只是
    分類器的雜訊」。`mem_hist_quantile` 是訂 `mem_hist_max` 的規則：真實測試集到訓練集最近鄰距離的這個分位數，
    無條件進位到整數。`budget_multipliers` 是預算探針量的倍數（1 是協定預算本身）。
    MNIST 的 profile 也帶著這一塊（預設值），只是沒有任何東西讀它。
    """

    tstr_range_pp: float = 2.0
    tstr_range_ceiling_std_multiple: float = 5.0
    mem_hist_quantile: float = 0.999
    budget_multipliers: tuple[int, ...] = (1, 2, 4)


# --------------------------------------------------------------------------------------
# Profile：把上面全部綁在一起，並提供 smoke 版本
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """一次執行所用的完整設定。寫進每個結果 JSON 的 `metadata.config`。"""

    name: str = "default"
    smoke: bool = False
    # Phase 11：資料集與先導的常數；MNIST 的預設值讓既有的每一個設定欄位原封不動
    data: DataConfig = field(default_factory=DataConfig)
    pilot: PilotConfig = field(default_factory=PilotConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    dit: DiTConfig = field(default_factory=DiTConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ae_train: AETrainConfig = field(default_factory=AETrainConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    figures: FigureConfig = field(default_factory=FigureConfig)
    # Phase 8
    vae: VAEConfig = field(default_factory=VAEConfig)
    vae_train: TrainConfig = field(default_factory=lambda: vae_train_config())
    gan: GANConfig = field(default_factory=GANConfig)
    gan2014: GANConfig = field(default_factory=gan2014_config)
    likelihood: LikelihoodConfig = field(default_factory=LikelihoodConfig)
    gmm: GMMConfig = field(default_factory=GMMConfig)


def vae_train_config(**overrides) -> TrainConfig:
    """設定 E 的訓練配方（§4.5）：共用迴圈，只換學習率、關掉 EMA 與裁剪、不丟標籤。

    AdamW 在 weight decay 為 0 時就是 Adam；`ema_decay = 0` 讓 EMA 的 shadow 每步都
    等於目前權重，checkpoint 的 `ema` 因此就是最終權重，下游沒有任何一支要改。
    `p_uncond = 0`：VAE 沒有 null token，這個欄位不會被讀到，設 0 只是讓 metadata 誠實。
    """
    base = dict(lr=1e-3, grad_clip=None, ema_decay=0.0, p_uncond=0.0)
    base.update(overrides)
    return TrainConfig(**base)


def default_profile() -> Profile:
    """完整協定。"""
    return Profile()


def smoke_profile() -> Profile:
    """CPU 上跑得完的小型化設定（§2.5）。

    這裡的每一項都不是隨意縮小的：
    - T = 50 但 β 端點依 §4.3 等比縮放，讓 √ᾱ_T 仍在 3e-3 量級，
      排程索引寫錯還是會被抓到。`ancestral_steps` 跟著等於 50——§4.6 規定祖先取樣
      走完全部 T 步，兩者不一致的話冒煙模式連取樣器都建不起來。
    - EMA 0.9 而非 0.999：512 張、batch 128 只有 4 個 optimiser step，
      0.999⁴ = 0.996 會讓取樣用的權重有 99.6% 還是初始化值，等於在測隨機網路。
    - judge 只訓練 2 個 epoch 並關掉 ≥99% 這道門檻，否則 §3.4 的
      「任何斷言失敗就非零退出」會讓 smoke 必定失敗；judge 又是 evaluate 的前提，
      不能省略。
    - 全部跑在 Phase 0 的合成 fixture 上，不下載資料，所以全新 clone 沒有網路也能通過。
    """
    return Profile(
        name="smoke",
        smoke=True,
        schedule=ScheduleConfig.for_timesteps(50),
        unet=UNetConfig(base_channels=16),
        dit=DiTConfig(hidden_size=32, depth=2),
        ae=AEConfig(channels=(8, 16, 32)),
        classifier=ClassifierConfig(),
        train=TrainConfig(epochs=1, ema_decay=0.9, train_images=512),
        ae_train=AETrainConfig(epochs=2),
        judge=JudgeConfig(epochs=2, enforce_min_accuracy=False),
        evaluation=EvalConfig(
            images_per_class=10,
            generation_batch=50,
            tstr_epochs=2,
            step_grid=(10,),
            # 必須等於 schedule 的 T：§4.6 規定祖先取樣走完全部 T 步，
            # 而 `registry.diffusion_sampler` 會擋下不相符的格位。兩者原本是 10 對 50，
            # 於是 `evaluate.py --smoke` 對任何祖先取樣的格位都直接失敗（見 `-61`）。
            ancestral_steps=50,
        ),
        # smoke 只跑一個 epoch，所以只可能有第 1 個快照；視覺化步數也跟著縮小。
        figures=FigureConfig(vis_steps=5, snapshot_epochs=(1,)),
        # Phase 8 的網路照同一套規則縮小：通道 8／16、d_z 4、GAN 只跑 4 次 G 更新
        # （512 張、batch 128；epochs = 1 讓那 4 步就是一個 epoch），IWAE k = 10、GMM K = 2。
        vae=VAEConfig(d_z=4, encoder_channels=(8, 16, 32), fc_dim=32, decoder_channels=(16, 8)),
        vae_train=vae_train_config(epochs=1, train_images=512),
        gan=GANConfig(
            generator_channels=(16, 16, 8),
            discriminator_channels=(8, 16, 16),
            budget_updates=4,
            epochs=1,
            standing_stats_batches=2,
            fd_probe_samples=100,
        ),
        gan2014=replace(
            gan2014_config(),
            mlp_hidden_z=16,
            mlp_hidden_y=16,
            mlp_hidden_joint=32,
            maxout_x=(16, 2),
            maxout_y=(8, 2),
            maxout_joint=(16, 2),
            budget_updates=4,
            epochs=1,
            fd_probe_samples=100,
        ),
        likelihood=LikelihoodConfig(iwae_k=10, chunk_images=10, chunk_samples=10),
        gmm=GMMConfig(components=2, em_steps=10),
    )


def with_dataset_shapes(profile: Profile, data: DataConfig) -> Profile:
    """把資料集的通道數與邊長套到每一個會看影像的網路設定上（plan.md §4.4 的 Phase 11 段落）。

    只換形狀，不換寬度、深度與任何配方：先導要問的是「換資料集之後」，不是「換一組調過的網路之後」。
    """
    c, size = data.channels, data.image_size
    return replace(
        profile,
        data=data,
        unet=replace(profile.unet, in_channels=c, out_channels=c),
        dit=replace(profile.dit, image_size=size, in_channels=c),
        ae=replace(profile.ae, in_channels=c, image_size=size),
        classifier=replace(profile.classifier, in_channels=c),
        vae=replace(profile.vae, in_channels=c, image_size=size),
        gan=replace(profile.gan, in_channels=c, image_size=size),
        gan2014=replace(profile.gan2014, in_channels=c, image_size=size),
    )


# CIFAR-10 的 `mem_hist_max`（plan.md §4.7 第 7 項）：第一格評估之前依作者 2026-09-16 訂的規則決定——
# 真實測試集到訓練集最近鄰距離的第 99.9 百分位，無條件進位到整數。`reference.py --sanity` 量出來之後在一個
# commit 裡寫進這裡；是 None 的時候 `evaluate.py` 拒絕評估任何格位（分箱一旦用過就不能再換）。
# 16.0 來自 Phase 11 任務 6 第一次 `--sanity`（`runs/cifar10/results/reference/metric_sanity.json` 的
# `mem_hist_max_rule`）：第 99.9 百分位 15.897，無條件進位是 16（CHANGELOG 2026-09-17-02）。
CIFAR10_MEM_HIST_MAX: float | None = 16.0

# 協定預算的 epoch 數（plan.md §4.5 的 Phase 11 段落，作者 2026-09-16 的決定）：預算維持 18,720 步，
# 50,000 張、batch 128、drop_last 時一個 epoch 是 390 步，恰好 48 個 epoch。
CIFAR10_EPOCHS = 48

# 潛空間 DiT 的 patch 大小（plan.md §4.4 的 Phase 17 段，作者 2026-10-05 的選擇）。潛碼的邊長是影像的四分之一，
# patch 1 讓每個潛碼位置自成一個 token（主資料集 64 個）。它是模組常數而不是 `DiTConfig` 的欄位：像素 DiT 的設定不變，
# 每個目錄序列化進 metadata 的設定也不會多出一個鍵；潛空間 DiT 實際用的設定由 `registry.latent_dit_config` 給。
LATENT_DIT_PATCH_SIZE = 1


def cifar10_profile(budget_multiplier: int = 1, ae_z_channels: int | None = None) -> Profile:
    """Phase 11 的 CIFAR-10 先導（plan.md §4.1、§4.4、§4.5、§4.7 第 7 項、§4.9）。

    與 MNIST 的協定只差四件事：形狀（`with_dataset_shapes`）；預算以步數計仍是 18,720 步，換成 48 個 epoch
    （GAN 的 18,720 次 G 更新同樣分成 48 個 epoch、每個 390 次）；閘門只記錄不擋（judge 的 99 % 與自編碼器的
    重建閘門是 MNIST 的值）；`mem_hist_max` 依規則在第一格之前固定。其餘每一個常數照舊。

    `budget_multiplier`（Phase 12，標記檔的欄位）把預算乘上去：epoch 數與 GAN 的更新數一起放大，
    每個 epoch 仍是 390 步，所以 2 倍就是 96 個 epoch、37,440 步。學習率等其他配方一律不動。
    """
    epochs = CIFAR10_EPOCHS * budget_multiplier
    base = with_dataset_shapes(default_profile(), CIFAR10_DATA)
    if ae_z_channels is not None:
        base = replace(base, ae=replace(base.ae, z_channels=ae_z_channels))
    return replace(
        base,
        name="cifar10" if budget_multiplier == 1 else f"cifar10_b{budget_multiplier}",
        train=replace(base.train, epochs=epochs),
        vae_train=replace(base.vae_train, epochs=epochs),
        gan=replace(base.gan, epochs=epochs, budget_updates=base.gan.budget_updates * budget_multiplier),
        gan2014=replace(base.gan2014, epochs=epochs, budget_updates=base.gan2014.budget_updates * budget_multiplier),
        judge=replace(base.judge, enforce_min_accuracy=False),
        ae_train=replace(base.ae_train, enforce_gate=False),
        evaluation=replace(base.evaluation, mem_hist_max=CIFAR10_MEM_HIST_MAX),
    )


def cifar10_primary_profile(budget_multiplier: int = 4, ae_z_channels: int | None = 12) -> Profile:
    """Phase 13：CIFAR-10 當主資料集的 profile（plan.md §4.9 Phase 13）。

    與 `cifar10_profile()` 的差別只有四件事，全部是「不再沿用 MNIST 的值」：
    1. 預算預設 4 倍（74,880 步、192 個 epoch），由標記檔的 `budget_multiplier` 給。
    2. judge 的門檻由 MNIST 的 99.0 % 改成 **0.80 並且會擋**——0.80 是由 Phase 11 同配方實測的 0.8224
       事先訂下的，judge 明顯變差時要停下來，而不是安靜地換掉特徵空間。
    3. 自編碼器的重建閘門**會擋**，TSTR 差的門檻放寬到 1.5 pp，judge 差那一項只記錄；
       訓練加上 `grad_clip = 1.0`（與擴散網路相同），因為這個配方在 30 個 epoch 裡會偶發地發散。
    4. 潛碼通道數預設 12（Phase 12 任務 3(b) 的決定）。

    其餘（網路、optimizer、無增強、EMA、評估常數、`w_main`、`mem_hist_max`）一律沿用。
    """
    base = cifar10_profile(budget_multiplier, ae_z_channels)
    return replace(
        base,
        name=f"cifar10_primary_b{budget_multiplier}",
        judge=replace(base.judge, min_test_accuracy=0.80, enforce_min_accuracy=True),
        ae_train=replace(base.ae_train, enforce_gate=True, gate_tstr_pp=1.5, gate_judge_enforced=False,
                         grad_clip=1.0),
    )


def cifar10_smoke_profile() -> Profile:
    """CIFAR-10 形狀的冒煙設定：smoke profile 的每一個縮小規則照舊，只換形狀並關掉自編碼器的閘門（冒煙打不到）。"""
    base = with_dataset_shapes(smoke_profile(), CIFAR10_DATA)
    return replace(base, name="cifar10_smoke", ae_train=replace(base.ae_train, enforce_gate=False))


def get_profile(smoke: bool) -> Profile:
    """所有腳本的統一入口：`--smoke` 直接轉成這裡的布林值，資料集與預算倍數由工作目錄的標記決定（`run_marker`）。"""
    marker = run_marker()
    if marker.dataset == "cifar10":
        if smoke:
            return cifar10_smoke_profile()
        if marker.study == "primary":
            return cifar10_primary_profile(marker.budget_multiplier, marker.ae_z_channels)
        return cifar10_profile(marker.budget_multiplier, marker.ae_z_channels)
    return smoke_profile() if smoke else default_profile()


__all__ = [
    "AEConfig",
    "AETrainConfig",
    "CIFAR10_DATA",
    "LATENT_DIT_PATCH_SIZE",
    "CIFAR10_EPOCHS",
    "CIFAR10_MEM_HIST_MAX",
    "ClassifierConfig",
    "DATASETS",
    "DATASET_ENV",
    "DATASET_MARKER",
    "DataConfig",
    "RunMarker",
    "STUDIES",
    "run_marker",
    "DiTConfig",
    "EvalConfig",
    "GANConfig",
    "GMMConfig",
    "JudgeConfig",
    "LikelihoodConfig",
    "PilotConfig",
    "Profile",
    "ScheduleConfig",
    "TrainConfig",
    "UNetConfig",
    "VAEConfig",
    "cifar10_profile",
    "cifar10_smoke_profile",
    "data_config",
    "dataset_name",
    "default_profile",
    "gan2014_config",
    "get_profile",
    "replace",
    "smoke_profile",
    "vae_train_config",
    "with_dataset_shapes",
]
