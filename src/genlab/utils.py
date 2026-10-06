# 共用工具：執行環境設定、輸出目錄的常數、種子推導、metadata 區塊、JSON 讀寫、計時、夾限統計（ClipStats）與影像網格。
"""讓每個數字都能回推到產生它的參數。

plan.md §2.3 第 1 條：「無法追溯到其參數的數字不是結果。」本模組提供那個追溯鏈的兩端——
`metadata_block()` 把版本、裝置、設定與種子一起寫進每份結果 JSON，
`derive_seed()` 讓每個種子都來自一個具名字串，而不是手挑的數字。
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


# --------------------------------------------------------------------------------------
# 目錄（plan.md §3.2）。一個目錄一個名字、一個定義，腳本一律從這裡匯入（§2.2 第 4 條）；
# checkpoints/、samples/、generated/ 是忽略的工件，各自定義在產生它們的模組裡。
# --------------------------------------------------------------------------------------

RESULTS_DIR = Path("results")
CELLS_DIR = RESULTS_DIR / "cells"
TRAIN_RESULTS_DIR = RESULTS_DIR / "train"
REFERENCE_DIR = RESULTS_DIR / "reference"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = Path("figures")
# Phase 8（§3.2、§4.8）：消融格位與變體網路的摘要不進 results/cells/ 與 results/train/，
# 主表、F1 到 F10 與等效 w 表才不會把它們當成主矩陣的一部分；VAE 的似然另放一個目錄。
PHASE8_DIR = RESULTS_DIR / "phase8"
ABLATION_CELLS_DIR = PHASE8_DIR / "ablation" / "cells"
ABLATION_TRAIN_DIR = PHASE8_DIR / "ablation" / "train"
# 2026-09-14-26 以前以 λ 成像的 CB 列格位（論文慣例，不是解碼器均值），同一個 id 已經以均值成像重跑；只搬不刪，消融表附對照。
SUPERSEDED_LAMBDA_DIR = PHASE8_DIR / "ablation" / "superseded_lambda"
VAE_LIKELIHOOD_DIR = PHASE8_DIR / "vae_likelihood"
# 不屬於任何矩陣的紀錄（plan.md §4.8，Phase 9 任務 1）：舊主設定 `cvae_cb_pixel` 在 E-lik 格位以外的 λ 成像格位，
# 以及舊變體 `cvae_cb_pixel_bern` 的格位、訓練摘要與似然。依「不刪除、只搬移」保留；`aggregate.py` 列出、不進統計。
ARCHIVE_DIR = PHASE8_DIR / "archive"
ARCHIVE_CELLS_DIR = ARCHIVE_DIR / "cells"
ARCHIVE_TRAIN_DIR = ARCHIVE_DIR / "train"
ARCHIVE_LIKELIHOOD_DIR = ARCHIVE_DIR / "vae_likelihood"
# Phase 9（§4.7 第 6 項、§4.8）：穩健性重打分的紀錄，一個特徵空間一個子目錄；各空間的參考列在 reference/。
ROBUSTNESS_DIR = RESULTS_DIR / "robustness"
ROBUSTNESS_REFERENCE_DIR = ROBUSTNESS_DIR / "reference"
# Phase 10（§4.7 第 5 項、§4.8）：每個有訓練的配方的訓練 FLOPs、受控短跑的量測，與每一批短跑的錨點紀錄。
TRAIN_COST_DIR = RESULTS_DIR / "train_cost"
# Phase 17 的診斷紀錄（plan.md §4.8）：DiT 的引導分支，分支的內積紀錄與交換集合的評分各一個子目錄。
PHASE17_DIR = RESULTS_DIR / "phase17"
DIT_GUIDANCE_DIR = PHASE17_DIR / "dit_guidance"
# t(0.975, dof)：MRD 與對比門檻只用得到少數幾個自由度（2 到 6 個種子），列成表比為了一個分位數引入 scipy 乾淨（§2.1）。
# 放在這裡是因為有兩處要用同一張表：`scripts/aggregate.py` 的門檻，與 Phase 18 的診斷腳本開跑前要過的前提。
T_975 = {2: 4.303, 4: 2.776, 6: 2.447, 8: 2.306, 10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101, 20: 2.086}
# Phase 18 的引導向量診斷（plan.md §4.8）：既有集合的補記、移植與時間窗的集合、類別掃描，都在矩陣之外。
PHASE18_DIR = RESULTS_DIR / "phase18"
GUIDANCE_VECTOR_DIR = PHASE18_DIR / "guidance_vector"
TRAIN_COST_FLOPS_DIR = TRAIN_COST_DIR / "flops"
TRAIN_COST_TIMING_DIR = TRAIN_COST_DIR / "timing"
TRAIN_COST_BATCHES_DIR = TRAIN_COST_DIR / "batches"


# --------------------------------------------------------------------------------------
# 執行環境
# --------------------------------------------------------------------------------------


def force_utf8_console() -> None:
    """把 stdout / stderr 固定為 UTF-8，並改成逐行輸出。

    Windows 上 Python 3.12 的標準輸出跟隨系統 locale（本機是 cp950），
    而 §2.2 規定所有散文用繁體中文，於是每支腳本印出的設定會變亂碼，
    重導到檔案時還可能丟出 UnicodeEncodeError。

    `line_buffering` 是另一件事：輸出不是終端機時 Python 會整塊緩衝，
    於是一個跑一小時的生成階段在檔案裡**完全沒有輸出**——「正在跑」與「卡死了」
    看起來一模一樣。`training.py` 早就逐行 flush 過（見 `-10`），
    但那是一處局部的修法；設在這裡，每一支腳本一次修好。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", line_buffering=True)


def setup_numerics() -> str:
    """依 §3.1 開啟 TF32，回傳實際用到的 API 名稱以便寫進 metadata。

    `allow_tf32` 這組旗標自 PyTorch 2.9 起棄用，官方文件明說不支援新舊混用，
    所以只在新屬性不存在時才回退，絕不同時設定兩者。
    """
    import torch

    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        return "fp32_precision"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return "allow_tf32"


def setup_runtime() -> str:
    """每支腳本開頭呼叫一次：固定輸出編碼並設定數值模式。"""
    force_utf8_console()
    return setup_numerics()


# --------------------------------------------------------------------------------------
# 種子（§2.3 第 2 條）
# --------------------------------------------------------------------------------------


def derive_seed(key: str) -> int:
    """從具名字串推導一個 32 位元種子。

    為什麼不直接挑數字：逐格手挑種子等於給了挑選結果的自由度。改成從一個描述用途與
    格位的字串雜湊出來，種子就變成可稽核的——看到 `gen|ddpm_unet_pixel|s0`
    就知道它是什麼，而且任何人都能重算。

    取 sha256 前 8 個十六進位字元（< 2³²），因為 `numpy.random.seed` 的上限剛好是 2³²−1，
    torch 與 random 也都接受這個範圍。
    """
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def seed_everything(seed: int) -> None:
    """把 torch、numpy 與 random 一起播種。

    §2.3 第 3 條只要求種子的來源可追溯，不要求跨 GPU 的位元級重現，
    所以這裡不強制 cuDNN 的 deterministic 模式——那會大幅拖慢卷積，
    而本專案的每一個結論都建立在三個訓練種子的 mean ± std 上，不靠單次逐位元相同。
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# metadata（§4.8）
# --------------------------------------------------------------------------------------


def git_commit() -> str:
    """目前的 commit；不在 git 倉庫內時回傳 "unknown"。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_plain(obj: Any) -> Any:
    """把 dataclass、tuple 等轉成可 JSON 序列化的結構。

    非有限的浮點數寫成字串 "inf"／"-inf"／"nan"：JSON 沒有無限大，而 `json.dumps` 預設
    會吐出非標準的 `Infinity`，瀏覽器與 jq 都讀不了。Phase 8 的 ψ = ∞（`psi_grid` 與
    `psi_main`）是目前唯一會走到這裡的值；cell 頂層的 `knob_value` 另外以 null 表示
    無限大（§4.8），因為它是要被聚合讀回來當數字用的欄位。
    """
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj


# §4.8 規定的 metadata 鍵。測試會直接比對這個常數，所以新增欄位一定要同步改計畫。
METADATA_KEYS = (
    "start_timestamp",
    "end_timestamp",
    "argv",
    "git_commit",
    "torch",
    "cuda",
    "cudnn",
    "gpu",
    "config",
    "seeds",
    "checkpoint",
    "generated_file",
)

# `fit` 是 Phase 8 的 `gauss`／`gmm` 取樣器在生成時擬合事後密度的種子（§4.8）；其他格位為 None。
SEED_KEYS = ("train", "gen", "tstr", "fit")


def metadata_block(
    *,
    start_timestamp: str,
    config: Any,
    seeds: dict[str, int | None] | None = None,
    checkpoint: str | Path | None = None,
    generated_file: str | Path | None = None,
    end_timestamp: str | None = None,
) -> dict[str, Any]:
    """組出 §4.8 的 metadata 區塊。

    版本與裝置資訊在這裡即時查詢而非由呼叫端傳入，是為了避免「記錄的環境」與
    「實際跑的環境」不一致——那正是最難事後察覺的一種再現性失效。
    """
    torch_version = cuda_version = cudnn_version = gpu_name = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cudnn_version = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    seed_block = {key: None for key in SEED_KEYS}
    if seeds:
        unknown = set(seeds) - set(SEED_KEYS)
        if unknown:
            raise ValueError(f"未知的種子欄位：{sorted(unknown)}；§4.8 只定義 {SEED_KEYS}")
        seed_block.update(seeds)

    return {
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp if end_timestamp is not None else utc_timestamp(),
        "argv": list(sys.argv),
        "git_commit": git_commit(),
        "torch": torch_version,
        "cuda": cuda_version,
        "cudnn": cudnn_version,
        "gpu": gpu_name,
        "config": to_plain(config),
        "seeds": seed_block,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "generated_file": str(generated_file) if generated_file is not None else None,
    }


# --------------------------------------------------------------------------------------
# JSON 讀寫
# --------------------------------------------------------------------------------------


def write_json(path: str | Path, payload: Any, *, overwrite: bool = False) -> Path:
    """寫出結果 JSON。

    預設拒絕覆寫：§2.4 第 3 條要求「永不覆寫既有的結果 JSON」，重算前必須在一個
    說明理由的 commit 裡先刪掉舊檔。靜默覆寫會讓表格裡的數字失去出處。
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} 已存在；依 §2.4 第 3 條，重算前要先在一個說明理由的 commit 裡刪除它")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_plain(payload), ensure_ascii=False, indent=2, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# 生成的截斷統計（plan.md §4.8 的 generation 區塊）
# --------------------------------------------------------------------------------------


class ClipStats:
    """累積取樣器輸出在量化前的越界統計。

    為什麼要量這個：§4.6 規定取樣器不 clamp 自己的輸出，clamp 與 uint8 量化只在
    `generate.py` 對像素張量發生一次。那一次 clamp 會丟掉多少資訊，是唯一能事後
    判斷「這個 cell 的影像有沒有在量化時被截掉一塊」的依據——沒有它，一個
    guidance 過大而開始發散的設定，看起來只會像是「分數比較低」。

    做成累積器而不是單一函式，是因為生成是分批進行的（§4.6 的 generation_batch），
    統計必須跨批次合併；只取最後一批會少算，逐批取平均在最後一批較小時會失準。

    **門檻是「越界超過一個 uint8 階」而不是「越界」**（§4.8）。原本用 |v| > 1 量過，
    在四個設定上都是 43–66%，健康與劣化之間差不到兩倍——因為 MNIST 的黑色背景正好
    坐在 −1.0 這個邊界上，模型輸出在它附近抖動，越界像素有 97–99% 是背景而不是筆畫，
    而越界量的中位數只有 2e-3，是一個量化階（2/255 ≈ 7.8e-3）的四分之一：那些像素
    不論截不截斷都量化到同一個值，clamp 其實什麼也沒丟。改成只數「越界超過一個階」
    之後，設計當時量的那四個設定給出 0.012 到 0.140，差 11 倍（那是選門檻時的量測，
    不是矩陣的範圍），而且意思變成可以直接讀的
    「截斷真的改變了儲存值的像素比例」。

    這是同一個陷阱的第二次修正：Phase 1 任務 7 原本數「uint8 為 0 或 255 的像素」，
    也被黑色背景主導（約 75%）。背景在邊界上，任何以邊界為門檻的統計都會被它淹沒。

    `max_abs` 只在有限值上取：非有限值另外用 `nonfinite_count` 記，
    混在一起的話一個 inf 就會把 max_abs 變成 inf，掩蓋掉其餘所有資訊。
    """

    # [-1, 1] 對應 256 個 uint8 階，所以一階是 2/255。
    UINT8_STEP = 2.0 / 255.0

    def __init__(self) -> None:
        self.outside = 0
        self.total = 0
        self.nonfinite_count = 0
        self.max_abs = 0.0

    def update(self, pixels: "Any") -> "ClipStats":
        import torch

        finite = torch.isfinite(pixels)
        self.nonfinite_count += int((~finite).sum())
        self.total += int(pixels.numel())

        values = pixels[finite]
        if values.numel():
            excess = values.abs() - 1.0
            self.outside += int((excess > self.UINT8_STEP).sum())
            self.max_abs = max(self.max_abs, float(values.abs().max()))
        return self

    def as_dict(self) -> dict[str, Any]:
        return {
            "clip_fraction": self.outside / self.total if self.total else 0.0,
            "max_abs": self.max_abs,
            "nonfinite_count": self.nonfinite_count,
        }


def clip_stats(pixels: "Any") -> dict[str, Any]:
    """單一張量的截斷統計。分批的情況用 `ClipStats` 累積。"""
    return ClipStats().update(pixels).as_dict()


# --------------------------------------------------------------------------------------
# 影像網格
# --------------------------------------------------------------------------------------


def save_image_grid(images, path, *, nrow: int) -> "Path":
    """把一批 [-1, 1] 的影像存成網格 PNG。

    用 torchvision 的 `make_grid` / `save_image`（§2.1 允許的兩個函式）。
    影像先線性映回 [0, 1]，且**不再** clamp：到這一步影像已經是 uint8 往返過的
    像素，值域本來就在範圍內；若在這裡再 clamp 一次，網格看到的就與寫進
    生成集合的不是同一份資料，肉眼檢查也就失去了它該有的診斷力。
    """
    from pathlib import Path as _Path

    from torchvision.utils import make_grid, save_image

    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_grid(images.detach().cpu().float().add(1.0).div(2.0), nrow=nrow, padding=2)
    save_image(grid, str(path))
    return path


# --------------------------------------------------------------------------------------
# 計時
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def timed(label: str = "") -> Iterator[dict[str, float]]:
    """量測一段區塊的 wall-clock 秒數。

    有 CUDA 時先 synchronize 再停錶：核心啟動是非同步的，不同步的話量到的是
    「送出工作的時間」而不是「做完工作的時間」，生成時間會被嚴重低估。
    """
    result: dict[str, float] = {}

    def _sync() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    _sync()
    start = time.perf_counter()
    try:
        yield result
    finally:
        _sync()
        result["seconds"] = time.perf_counter() - start
        if label:
            result["label"] = label  # type: ignore[assignment]


__all__ = [
    "ABLATION_CELLS_DIR",
    "ABLATION_TRAIN_DIR",
    "ARCHIVE_CELLS_DIR",
    "ARCHIVE_DIR",
    "ARCHIVE_LIKELIHOOD_DIR",
    "ARCHIVE_TRAIN_DIR",
    "CELLS_DIR",
    "ClipStats",
    "FIGURES_DIR",
    "METADATA_KEYS",
    "PHASE8_DIR",
    "REFERENCE_DIR",
    "SUPERSEDED_LAMBDA_DIR",
    "T_975",
    "RESULTS_DIR",
    "ROBUSTNESS_DIR",
    "ROBUSTNESS_REFERENCE_DIR",
    "SEED_KEYS",
    "TABLES_DIR",
    "TRAIN_COST_BATCHES_DIR",
    "DIT_GUIDANCE_DIR",
    "GUIDANCE_VECTOR_DIR",
    "PHASE17_DIR",
    "PHASE18_DIR",
    "TRAIN_COST_DIR",
    "TRAIN_COST_FLOPS_DIR",
    "TRAIN_COST_TIMING_DIR",
    "TRAIN_RESULTS_DIR",
    "VAE_LIKELIHOOD_DIR",
    "clip_stats",
    "derive_seed",
    "force_utf8_console",
    "git_commit",
    "metadata_block",
    "read_json",
    "save_image_grid",
    "seed_everything",
    "setup_numerics",
    "setup_runtime",
    "timed",
    "to_plain",
    "utc_timestamp",
    "write_json",
]
