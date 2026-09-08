# 全專案的設定值。plan.md §4 的每個數字都只在這裡出現一次，其他模組一律讀這裡。
"""模型、訓練與評估的設定，以及 smoke profile。

為什麼集中在一個檔案：plan.md §4.9 把一批數值標為 protocol constant，只有作者能改。
如果同一個常數散落在多處，改一處而漏掉另一處就會產生無法追溯的結果。這裡讓每個常數
只有一個定義點，`utils.metadata_block()` 再把整份設定寫進每個結果 JSON，
使任何一個數字都能回推到產生它的參數（§2.3 第 1 條）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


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

    同一個類別要同時吃 28×28（像素）與 7×7（潛空間），所以上採樣是插值到對應 skip 的
    空間大小，而不是固定放大兩倍：28→14→7 與 7→4→2 都能還原回去。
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

    β_kl = 1e-4 對上「在 784 個像素上加總」的重建 MSE，等於讓重建項主導，
    這正是 LDM 的作法：潛空間要好解碼，不必真的接近標準常態，
    分布的尺度改由 `scale_factor` 事後校正。
    解碼器最後一層是線性的（不接 tanh），因為目標本來就落在 [-1, 1]，MSE 直接比對即可。
    """

    in_channels: int = 1
    channels: tuple[int, ...] = (32, 64, 128)
    z_channels: int = 4
    beta_kl: float = 1e-4
    num_groups: int = 8


@dataclass(frozen=True)
class ClassifierConfig:
    """judge，同時是 TSTR／TRTS 的分類器與 FD／PRDC 的特徵空間。

    只在前兩個 block 之後做 max-pool（28 → 14 → 7），第三個 block 維持 7×7。
    若三個 block 都 pool 會得到 3×3，接著 adaptive pool 到 4×4 就變成上採樣：
    不增加任何資訊，卻讓這個 256 維空間實際是從 3×3 導出的——而全部 108 個 cell 的
    FD 與 PRDC 都活在這個空間裡。
    """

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
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    p_uncond: float = 0.1  # 訓練時逐樣本獨立把標籤換成 null token 的機率（§4.2）
    drop_last: bool = True
    train_images: int | None = None  # None 代表用完整的 60,000 張


@dataclass(frozen=True)
class AETrainConfig:
    """自編碼器的訓練配方。不用 EMA；訓練時間單獨計入軸向 C。"""

    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3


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
# 取樣與評估（§4.6、§4.7）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    """生成與評估的協定常數。

    `generation_batch` 預設 250 而非 §4.6 寫的 1000。原本的理由是記憶體：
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
    # 上界取 8 而不是 16，是量過真實資料的結果：測試集對訓練集的最近鄰 L2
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


# --------------------------------------------------------------------------------------
# Profile：把上面全部綁在一起，並提供 smoke 版本
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """一次執行所用的完整設定。寫進每個結果 JSON 的 `metadata.config`。"""

    name: str = "default"
    smoke: bool = False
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
            # 而 `evaluate.build_sampler` 會擋下不相符的格位。兩者原本是 10 對 50，
            # 於是 `evaluate.py --smoke` 對任何祖先取樣的格位都直接失敗（見 `-61`）。
            ancestral_steps=50,
        ),
        # smoke 只跑一個 epoch，所以只可能有第 1 個快照；視覺化步數也跟著縮小。
        figures=FigureConfig(vis_steps=5, snapshot_epochs=(1,)),
    )


def get_profile(smoke: bool) -> Profile:
    """所有腳本的統一入口：`--smoke` 直接轉成這裡的布林值。"""
    return smoke_profile() if smoke else default_profile()


__all__ = [
    "AEConfig",
    "AETrainConfig",
    "ClassifierConfig",
    "DiTConfig",
    "EvalConfig",
    "JudgeConfig",
    "Profile",
    "ScheduleConfig",
    "TrainConfig",
    "UNetConfig",
    "default_profile",
    "get_profile",
    "replace",
    "smoke_profile",
]
