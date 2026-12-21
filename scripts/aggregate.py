# 表格、F 系列圖、figures/index.html 與可攜版的檢視頁，並改寫 README 的兩個標記區塊；CIFAR-10 的執行目錄各寫自己的表與頁（plan.md §4.10）。
"""只讀 `results/`，把已經記錄下來的數字整理成表格與檢視頁。

與 `figures.py` 嚴格分工（plan.md §4.10 規則 1）：這支腳本**永遠不載入 checkpoint
或生成集合**。理由是 §2.3 第 4 條——表格與圖裡的每個數字都必須能回到某個 JSON。
如果這支腳本能自己跑模型，就可能產生一個沒有任何 JSON 記錄過的數字，
而那種數字事後無法查證是用什麼設定算出來的。

每一節都只列出 `results/` 裡實際存在的東西：沒有 cell JSON 就沒有表格與 F 系列圖，
沒有參考 JSON 就說缺了哪一份。頁面因此不需要知道專案走到第幾個 phase：
寫死的階段名會隨進度過時，而且頁上沒有任何東西會提醒它過時了（CHANGELOG `-54`）。

MNIST 根目錄由 `main` 產生全部的表、F 系列圖、README 區塊與檢視頁；CIFAR-10 的三個執行目錄
（先導、Phase 12 的研究、Phase 13 起的主資料集）依標記檔分到 `pilot_main` 或 `study_main`，只寫自己的那一份。

頁面上的散文一律繁體中文（plan.md §2.2 第 2 條）。中文放在 HTML 而不是 PNG 裡，
是因為 matplotlib 的預設字型沒有中文字符（plan.md §4.10 規則 2）——瀏覽器沒有這個問題。
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")  # 無視窗環境；必須在 pyplot 之前設定
import matplotlib.pyplot as plt
import torch

from genlab import registry
from genlab.config import dataset_name, get_profile, run_marker
from genlab.eval import guidance_branches as guidance
from genlab.eval import guidance_vector as gvec
from genlab.eval.feature_spaces import (
    AGREEMENT_ABSOLUTE,
    AGREEMENT_FD_RELATIVE,
    PROTOCOL_SPACE,
    ROBUST_SPACES,
    SPACE_SPECS,
    agreement,
)
from genlab.matrix import (
    ALL_VARIANTS,
    COMBINATION_MODELS,
    DIFFUSION_MODELS,
    DIFFUSION_SAMPLERS,
    E_LIK_VARIANTS,
    KNOB_BY_SAMPLER,
    PILOT_STEPS,
    PILOT_VARIANTS,
    TRAIN_SEEDS,
    VARIANTS,
    base_model,
    build_ablation_matrix,
    build_main_matrix,
    build_matrix,
    cell_knob,
    format_knob_value,
    main_knob_value,
    make_cell_id,
    parse_cell_id,
    unsharpened_knob_value,
)
from genlab.utils import (
    DIT_GUIDANCE_DIR,
    ABLATION_CELLS_DIR,
    ABLATION_TRAIN_DIR,
    ARCHIVE_CELLS_DIR,
    ARCHIVE_LIKELIHOOD_DIR,
    CELLS_DIR,
    FIGURES_DIR,
    GUIDANCE_VECTOR_DIR,
    REFERENCE_DIR,
    RESULTS_DIR,
    ROBUSTNESS_DIR,
    ROBUSTNESS_REFERENCE_DIR,
    SUPERSEDED_LAMBDA_DIR,
    T_975,
    TABLES_DIR,
    TRAIN_COST_BATCHES_DIR,
    TRAIN_COST_FLOPS_DIR,
    TRAIN_COST_TIMING_DIR,
    TRAIN_RESULTS_DIR,
    VAE_LIKELIHOOD_DIR,
    git_commit,
    read_json,
    setup_runtime,
    utc_timestamp,
)

INDEX_PATH = FIGURES_DIR / "index.html"


def use_smoke_outputs() -> None:
    """冒煙模式的表、F 圖、`figures_log.json` 與檢視頁寫到 smoke 子目錄（Phase 9 任務 8）。

    正式的 `results/tables/`、F 圖與 `index.html` 都是追蹤中的紀錄；冒煙模式寫進正式位置，下一個 commit 就會拿冒煙的
    輸出取代真的結果。README 在冒煙模式本來就不碰。所有寫檔的函式都在呼叫時才讀這三個名字。
    """
    global FIGURES_DIR, TABLES_DIR, INDEX_PATH
    FIGURES_DIR = FIGURES_DIR / "smoke"
    TABLES_DIR = TABLES_DIR / "smoke"
    INDEX_PATH = FIGURES_DIR / "index.html"


def log_path() -> Path:
    """`figures_log.json` 的位置，**每次呼叫時**由 FIGURES_DIR 算出。

    做成函式而不是模組常數：常數在 import 時就固定了，測試用 monkeypatch 換掉
    FIGURES_DIR 之後它仍然指向真正的 `figures/`，於是測試讀到的是倉庫裡的實際 log。
    那種測試會因為檔名恰好相同而通過，卻完全沒有在測它以為在測的東西。
    """
    return FIGURES_DIR / "figures_log.json"

# V 圖依軸向分組（plan.md §4.10 的檢視頁）。分組的依據是每筆紀錄自己帶的 `axis`
# 而不是圖 id：V1／V4／V6／V11 都是「每個模型一張」，依 id 分組會把四個模型的
# V1 全部塞進基準那一組，於是做完一個軸向之後，那個軸向在頁面上仍然是空的。
# 跨軸向比較的圖（V3、V5、V7、V10）標成 shared，單獨一組放在最後。
AXIS_GROUPS = [
    ("baseline", "基準 DDPM"),
    ("A", "軸向 A：DDIM 取樣器"),
    ("B", "軸向 B：Flow Matching 目標"),
    ("C", "軸向 C：潛空間"),
    ("D", "軸向 D：DiT 骨幹"),
    ("E", "設定 E：VAE"),
    ("F", "設定 F：GAN"),
    ("F0", "診斷 F0：2014 年的 MLP GAN"),
    ("C-link", "診斷 C-link：軸向 C 的自編碼器配三種先驗"),
    ("shared", "跨軸向共用"),
]

# Phase 17 的三個組合軸向（plan.md §4.8）。只在主資料集目錄出現：直接加進上面的清單，MNIST 的頁會多出「尚未開始」的軸向。
PHASE17_AXIS_GROUPS = [
    ("BC", "組合 B＋C：潛空間的 Flow Matching"),
    ("CD", "組合 C＋D：潛空間的 DiT"),
    ("BCD", "組合 B＋C＋D：潛空間的 Flow Matching DiT"),
]


def axis_groups() -> list[tuple[str, str]]:
    """檢視頁的軸向分組：`AXIS_GROUPS`，主資料集目錄在「跨軸向共用」之前多三個組合軸向。每次呼叫都讀模組的清單。"""
    groups = list(AXIS_GROUPS)
    if is_primary_directory():
        shared = [group for group in groups if group[0] == "shared"]
        groups = [group for group in groups if group[0] != "shared"] + PHASE17_AXIS_GROUPS + shared
    return groups

# F 系列不分軸向：每一張都是跨設定的比較。F9／F10 是 Phase 8 的跨家族平面（§4.10）。
# F12 到 F14 是 Phase 17 的三張（積分器、變因組合、DiT 的引導分支），F15 起是 Phase 18 的；都只在主資料集目錄有。
F_SERIES_IDS = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "F13", "F14", "F15", "F16", "F17"]

# 擴散設定的主 guidance 權重（§4.9 的 protocol constant）。F1–F8 只畫五個擴散設定，
# 都在這個值上；Phase 8 的 E／F 各有自己的旋鈕主值，由 `main_knob_value` 給。
W_MAIN = main_knob_value("w")
# F7 直方圖的右緣（§4.8 的 `mem_hist_max`，protocol constant）：由設定決定，不在圖裡寫死。
MEM_HIST_MAX = get_profile(False).evaluation.mem_hist_max

STYLE = """
body { font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
       max-width: 1100px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.7;
       color: #1a1a1a; background: #fdfdfc; }
/* 手機：沒有下面這兩條，頁面會以桌面寬度渲染再整頁縮小，字小到看不清；
   而格位瀏覽器有二十幾欄，一定會撐破畫面。表格自己可以橫向捲動，頁面就不會。 */
table { display: block; overflow-x: auto; max-width: 100%; white-space: nowrap; }
h1 { font-size: 1.6rem; margin-bottom: 0.2rem; }
h2 { font-size: 1.2rem; margin-top: 2.5rem; border-bottom: 1px solid #ddd;
     padding-bottom: 0.3rem; }
h3 { font-size: 1.0rem; margin-top: 1.8rem; }
.meta { color: #666; font-size: 0.85rem; margin-bottom: 2rem; }
.meta code { background: #f0f0ee; padding: 0.1rem 0.3rem; border-radius: 3px; }
figure { margin: 1.5rem 0 2.5rem; }
figure img { max-width: 100%; height: auto; border: 1px solid #ddd;
             image-rendering: pixelated; background: #fff; }
figcaption { font-size: 0.88rem; color: #333; margin-top: 0.6rem;
             padding-left: 0.8rem; border-left: 3px solid #ccc; }
.empty { color: #888; font-style: normal; font-size: 0.9rem; }
table { border-collapse: collapse; font-size: 0.85rem; margin: 1rem 0; }
img { max-width: 100%; height: auto; }
th, td { border: 1px solid #ddd; padding: 0.3rem 0.6rem; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f4f4f2; }
"""


def esc(value: object) -> str:
    return html.escape(str(value))


def esc_caption(value: object) -> str:
    """Caption 專用：HTML escape 之後，把 markdown 的 `**強調**` 換成 `<strong>`。

    Caption 是用 markdown 的粗體書寫的（`figures_log.json` 保留原文），但這一頁是
    HTML，只 escape 不轉換的話讀者看到的是字面上的星號。

    **順序不能顛倒**：先 escape 再替換，`<strong>` 才是這個函式唯一放行的標記；
    先替換再 escape 會把標記本身也 escape 掉，而先讓 caption 通過任何未 escape 的
    路徑等於開一個注入口。單獨一個 `*` 或落單的 `**` 保持原樣。
    """
    escaped = html.escape(str(value))
    parts = escaped.split("**")
    if len(parts) % 2 == 0:  # 星號數量是奇數，配不成對，原樣送出
        return escaped
    out = [parts[0]]
    for index in range(1, len(parts), 2):
        out.append(f"<strong>{parts[index]}</strong>")
        out.append(parts[index + 1])
    return "".join(out)


def num(value: object, spec: str = ".4f") -> str:
    """格式化一個可能不存在的數字。

    `dict.get(key, default)` 擋不住「鍵存在但值是 null」——而那正是常見的情形
    （例如 CPU 上的 `peak_vram_bytes`、還沒跑完的 `final_loss`）。
    直接對 None 套 `:.5f` 會丟 TypeError，一份有缺值的 JSON 就會讓整頁生不出來。
    """
    if value is None or isinstance(value, bool):
        return "—"
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------------------
# 表格（plan.md §2.3 第 4 條：表格永遠由這支腳本產生，不手動編輯）
# --------------------------------------------------------------------------------------

# `all_cells.csv` 的欄位。(標題, 取值路徑) —— 路徑用點分隔，None 會印成空字串。
CELL_COLUMNS = [
    ("cell_id", "cell_id"),
    ("model", "model"),
    ("axis", "axis"),
    ("sampler", "sampler"),
    ("steps", "steps"),
    ("w", "w"),
    ("knob", "knob"),
    ("knob_value", "knob_value"),
    ("train_seed", "train_seed"),
    ("valid", "valid"),
    ("tstr", "tstr.accuracy"),
    ("tstr_train", "tstr.train_accuracy"),
    ("trts", "trts.accuracy"),
    ("fd", "features.fd"),
    ("precision", "features.prdc.precision"),
    ("recall", "features.prdc.recall"),
    ("density", "features.prdc.density"),
    ("coverage", "features.prdc.coverage"),
    ("mem_rate", "memorization.mem_rate"),
    ("min_dist", "memorization.min_dist"),
    ("median_dist", "memorization.median_dist"),
    ("tau", "memorization.tau"),
    ("clip_fraction", "generation.clip_fraction"),
    ("max_abs", "generation.max_abs"),
    ("nonfinite_count", "generation.nonfinite_count"),
    ("peak_vram_bytes", "generation.peak_vram_bytes"),
    ("params", "efficiency.params"),
    ("gflops_forward", "efficiency.gflops_forward"),
    ("nfe", "efficiency.nfe"),
    ("train_seconds", "efficiency.train_seconds"),
    ("gen_seconds", "efficiency.gen_seconds"),
    ("gen_seconds_per_image", "efficiency.gen_seconds_per_image"),
]

# F1–F8 比較的五個擴散設定（§4.7 結尾、§4.10）。順序固定，這樣表格逐次可比。
MAIN_CONFIGURATIONS = [
    ("baseline", "ddpm_unet_pixel", "ancestral", 1000),
    ("A: ddim50", "ddpm_unet_pixel", "ddim", 50),
    ("B: euler50", "fm_unet_pixel", "euler", 50),
    ("C: latent", "ddpm_unet_latent", "ancestral", 1000),
    ("D: DiT", "ddpm_dit_pixel", "ancestral", 1000),
]

# 主資料集目錄（plan.md §4.10 的 Phase 13–16 段）的 F 系列主設定。CIFAR-10 的 w 網格走 50 步的確定性取樣器
# （§4.9 Phase 12 第 1 點、Phase 13 第 4 點），祖先取樣只有 w = 1 與 w_main 兩個點；沿用上面那五個（潛空間與 DiT 是祖先取樣）
# 的話，那兩條線就只有兩個點，w 網格的格位一格都畫不出來。所以潛空間與 DiT 換成 DDIM-50；基準的祖先取樣那一條留著，
# 它是 w 曲線與 1000 步取樣器（也是與 MNIST 同取樣器）之間的橋。標籤帶取樣器，圖例才看得出每條線是什麼。
CIFAR10_PRIMARY_MAIN_CONFIGURATIONS = [
    ("baseline: ancestral1000", "ddpm_unet_pixel", "ancestral", 1000),
    ("A: ddim50", "ddpm_unet_pixel", "ddim", 50),
    ("B: euler50", "fm_unet_pixel", "euler", 50),
    ("C: latent ddim50", "ddpm_unet_latent", "ddim", 50),
    ("D: DiT ddim50", "ddpm_dit_pixel", "ddim", 50),
]


def is_primary_directory() -> bool:
    """工作目錄是不是 CIFAR-10 的主資料集目錄（標記檔 `study = primary`）。"""
    marker = run_marker()
    return marker.dataset == "cifar10" and marker.study == "primary"


def main_configurations() -> list[tuple[str, str, str, int]]:
    """F 系列比較的五個主設定：主資料集目錄走它自己的取樣器協定，其餘目錄維持 `MAIN_CONFIGURATIONS`。

    Phase 11／12 的目錄不跟著改：它們追蹤中的圖是用 MNIST 的五個設定畫的，改了之後重跑會畫出不同的圖
    （plan.md §4.10：「The directories of Phases 11 and 12 keep the behaviour they were produced with」）。
    """
    return CIFAR10_PRIMARY_MAIN_CONFIGURATIONS if is_primary_directory() else MAIN_CONFIGURATIONS


# 主表的列：五個擴散設定在 w_main，加上 Phase 8 的 E（`prior` 在 tau_main）與 F（`direct` 在 psi_main）
# （§4.10）。F0 與 C-link 是診斷，不進主表（§1.2）；E／F 的旋鈕與 w 不同、不配平參數，
# 表裡並列的是同一套協定下的指標，不是旋鈕值。
MAIN_TABLE_ROWS = MAIN_CONFIGURATIONS + [
    ("E: VAE", "cvae_bern_pixel", "prior", 1),
    ("F: GAN", "cgan_sn_pixel", "direct", 1),
]

# 未銳利化操作點表的列（§4.10）：主表的七列加上兩個診斷——F0 與 C-link 的三個取樣器——每一列都在自己旋鈕的
# 恆等值上（擴散 w = 1、E 與 C-link τ = 1、F 與 F0 ψ = ∞；`matrix.UNSHARPENED_KNOB_VALUE`）。
UNSHARPENED_ROWS = MAIN_TABLE_ROWS + [
    ("F0: GAN 2014", "cgan_mlp2014_pixel", "direct", 1),
    ("C-link: prior", "ae_prior_latent", "prior", 1),
    ("C-link: gauss", "ae_prior_latent", "gauss", 1),
    ("C-link: gmm", "ae_prior_latent", "gmm", 1),
]

# 旋鈕在表格裡的寫法（`.md` 用符號；`.csv` 用 §4.8 的識別字 w／tau／psi）。
KNOB_SYMBOL = {"w": "w", "tau": "τ", "psi": "ψ"}


def dig(data: dict, path: str):
    """依點分隔的路徑取值；中途缺鍵就回 None。"""
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def knob_of(cell: dict) -> tuple[str, float]:
    """一格的 (旋鈕名, 旋鈕值)，由 `cell_id` 反解（§4.8）。

    Phase 8 之前的 108 份 JSON 沒有 `knob`／`knob_value` 兩個鍵，ψ = ∞ 的 `knob_value` 是 null，
    所以讀取端一律走 `cell_id`。沒有 `cell_id` 的字典（測試裡的合成格位）退回 `("w", w)`。
    """
    if "cell_id" in cell:
        return cell_knob(cell)
    return "w", cell["w"]


def knob_text(knob: str, value: float) -> str:
    """`w = 2`、`τ = 1`、`ψ = ∞`：表格與標題用的旋鈕字串。"""
    shown = "∞" if value == float("inf") else f"{value:g}"
    return f"{KNOB_SYMBOL[knob]} = {shown}"


def load_cells() -> list[dict]:
    """讀回所有 cell JSON，依 cell_id 排序。"""
    if not CELLS_DIR.exists():
        return []
    return [read_json(p) for p in sorted(CELLS_DIR.glob("*.json"))]


def write_all_cells_csv(cells: list[dict]) -> Path:
    """每個格位一列，**含無效的格位**。

    這份是完整紀錄，所以 `valid = false` 的也留著並用該欄標示；主表與圖才排除它們。
    兩者的分工是刻意的：排除掉的東西必須仍然查得到，否則「為什麼少了一格」
    就沒有地方可以回答。

    `knob`／`knob_value` 兩欄對每一格都填（由 `cell_id` 反解），108 份舊 JSON 也一樣：
    這份 CSV 是給程式讀的，一個「舊格位這兩欄是空的」的例外等於要下游自己再解析一次 id。
    ψ = ∞ 寫成 `inf`。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / "all_cells.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([title for title, _ in CELL_COLUMNS])
        for cell in cells:
            knob, value = knob_of(cell)
            filled = {**cell, "knob": knob, "knob_value": "inf" if value == float("inf") else value}
            writer.writerow(["" if (v := dig(filled, p)) is None else v for _, p in CELL_COLUMNS])
    return path


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """回傳 (平均, 樣本標準差)。只有一個值時標準差是 None 而不是 0。

    0 會被讀成「三個種子完全一致」，而實際上是「只有一個種子」。§4.7 要求主表
    以 mean ± std 呈現三個種子，在種子還沒跑齊的階段就必須看得出差別。
    """
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, variance**0.5


def format_pm(mean: float | None, std: float | None, spec: str = ".4f") -> str:
    if mean is None:
        return "—"
    if std is None:
        return format(mean, spec)
    return f"{format(mean, spec)} ± {format(std, spec)}"


# 主表的欄位定義。`.md` 與 `.csv` 共用同一份，兩份輸出因此不可能長出不同的欄位。
MAIN_COLUMNS = [
    ("TSTR", "tstr.accuracy", ".4f"),
    ("TRTS", "trts.accuracy", ".4f"),
    ("FD", "features.fd", ".2f"),
    ("density", "features.prdc.density", ".3f"),
    ("coverage", "features.prdc.coverage", ".3f"),
    ("mem_rate", "memorization.mem_rate", ".4f"),
]
def _scaled(large: str, small: str, threshold: float = 10.0):
    """兩段式格式：大於門檻用擴散尺度的格式，小於門檻用有效位數——
    一次前向的模型每張 0.03 GFLOPs、整個集合 0.2 秒，用 `{:.1f}` 與 `{:.0f}` 會印成 0.0 與 0。"""
    return lambda value: format(value, large) if abs(value) >= threshold else format(value, small)


MAIN_SINGLE = [
    ("參數", "efficiency.params", "{:,}"),
    ("GFLOPs/張", None, _scaled(".1f", ".3g")),
    ("NFE", "efficiency.nfe", "{}"),
    ("訓練秒數", "efficiency.train_seconds", "{:.0f}"),
    ("生成秒數", "efficiency.gen_seconds", _scaled(".0f", ".2g")),
]


def format_single(fmt, value) -> str:  # noqa: ANN001
    """`MAIN_SINGLE` 的格式可以是 str.format 的樣板或一個可呼叫物。"""
    return fmt(value) if callable(fmt) else fmt.format(value)
# `.md` 用顯示標題，`.csv` 的欄名是 §4.8 的識別字（§2.2 第 2 條：JSON 鍵與欄位名一律英文）。
CSV_KEYS = {
    "TSTR": "tstr",
    "TRTS": "trts",
    "FD": "fd",
    "density": "density",
    "coverage": "coverage",
    "mem_rate": "mem_rate",
    "參數": "params",
    "GFLOPs/張": "gflops_per_image",
    "NFE": "nfe",
    "訓練秒數": "train_seconds",
    "生成秒數": "gen_seconds",
}


def per_image_gflops(cell: dict) -> float | None:
    """每張影像的總計算量 = 單次前向 × NFE，軸向 C 再加上解碼器一次（§4.7 第 5 項）。

    解碼器**不乘 NFE**：擴散在潛空間走完 1000 步，解碼只發生在最後一次。
    併進去乘 NFE 會讓軸向 C 的成本被高估 1000 倍。
    """
    gflops = dig(cell, "efficiency.gflops_forward")
    nfe = dig(cell, "efficiency.nfe")
    if not gflops or not nfe:
        return None
    return gflops * nfe + (dig(cell, "efficiency.gflops_decoder") or 0.0)


def main_table_rows(cells: list[dict], w_main: float, evaluation=None, table_rows=None, columns=None) -> list[dict]:
    """主表的內容，尚未格式化。`.md` 與 `.csv` 都由這裡取數字。

    只納入 `valid` 的格位（§4.8）：一個發散的格位進了表，就變成一個看起來正常的數字。
    每一列在自己旋鈕的主值上：擴散設定是 `w_main`，E 是 tau_main、F 是 psi_main（§4.7 結尾）；
    旋鈕由 `cell_id` 反解，所以 108 份沒有 `knob` 鍵的舊 JSON 也選得到。
    """
    rows = []
    for label, model, sampler, steps in (table_rows if table_rows is not None else MAIN_TABLE_ROWS):
        knob = KNOB_BY_SAMPLER[sampler]
        target = w_main if knob == "w" else main_knob_value(knob, evaluation)
        group = [
            c for c in cells
            if c.get("valid", True)
            and c["model"] == model and c["sampler"] == sampler and c["steps"] == steps
            and knob_of(c) == (knob, target)
        ]
        row = {"label": label, "model": model, "sampler": sampler, "steps": steps,
               "knob": knob, "knob_value": target,
               "n": len(group), "metrics": {}, "single": {}}
        for title, path_, _ in (columns if columns is not None else MAIN_COLUMNS):
            values = [dig(c, path_) for c in group if dig(c, path_) is not None]
            row["metrics"][title] = mean_std(values) if values else (None, None)
        first = group[0] if group else None
        for title, path_, _ in MAIN_SINGLE:
            if first is None:
                row["single"][title] = None
            elif title == "GFLOPs/張":
                row["single"][title] = per_image_gflops(first)
            else:
                row["single"][title] = dig(first, path_)
        rows.append(row)
    return rows


def unsharpened_rows(cells: list[dict]) -> list[dict]:
    """未銳利化操作點表的內容（§4.10）：`UNSHARPENED_ROWS` 的每一列在自己旋鈕的恆等值上，六個指標欄的 mean ± std。

    與 `main_table_rows` 的差別只有目標值：那裡是 w_main／tau_main／psi_main，這裡一律是 `unsharpened_knob_value`
    （w = 1、τ = 1、ψ = ∞；§4.2）。沒有效率欄——那些數字不隨旋鈕變，主表已經有了。
    """
    rows = []
    for label, model, sampler, steps in UNSHARPENED_ROWS:
        knob = KNOB_BY_SAMPLER[sampler]
        target = unsharpened_knob_value(knob)
        group = [
            c for c in cells
            if c.get("valid", True)
            and c["model"] == model and c["sampler"] == sampler and c["steps"] == steps
            and knob_of(c) == (knob, target)
        ]
        row = {"label": label, "model": model, "sampler": sampler, "steps": steps,
               "knob": knob, "knob_value": target, "n": len(group), "metrics": {}}
        for title, path_, _ in MAIN_COLUMNS:
            values = [dig(c, path_) for c in group if dig(c, path_) is not None]
            row["metrics"][title] = mean_std(values) if values else (None, None)
        rows.append(row)
    return rows


def sharpening_shift_text(cells: list[dict], w_main: float) -> tuple[str, bool] | None:
    """擴散設定由 w = 1 到 w_main，TRTS 與 coverage 的種子平均怎麼動：(那一句, 是否「TRTS 全升且 coverage 全降」)。

    讀法那一行的方向詞由數字決定（全升寫「升到」、全降寫「降到」、否則寫「變為」）；
    「銳利化讓類別更忠實、但更不多樣」只在兩個方向都成立時才寫成肯定句（§2.2 第 10 條）。
    五個設定裡沒有一個在兩個 w 上都有格位就回 None。
    """
    def seed_mean(model: str, sampler: str, steps: int, target: float, path_: str) -> float | None:
        values = [
            dig(c, path_) for c in cells
            if c.get("valid", True) and c["model"] == model and c["sampler"] == sampler and c["steps"] == steps
            and knob_of(c) == ("w", target) and dig(c, path_) is not None
        ]
        return sum(values) / len(values) if values else None

    unsharp = unsharpened_knob_value("w")
    quads = []
    for _, model, sampler, steps in MAIN_CONFIGURATIONS:
        quad = tuple(
            seed_mean(model, sampler, steps, target, path_)
            for target in (unsharp, w_main) for path_ in ("trts.accuracy", "features.prdc.coverage")
        )
        if all(v is not None for v in quad):
            quads.append(quad)
    if not quads:
        return None

    def span(index: int, spec: str) -> str:
        lo, hi = min(q[index] for q in quads), max(q[index] for q in quads)
        return format(lo, spec) if lo == hi else f"{format(lo, spec)}–{format(hi, spec)}"

    def move(before: int, after: int, spec: str) -> tuple[str, int]:
        deltas = [q[after] - q[before] for q in quads]
        direction = 1 if all(d > 0 for d in deltas) else -1 if all(d < 0 for d in deltas) else 0
        word = {1: "升到", -1: "降到", 0: "變為"}[direction]
        return f"{span(before, spec)} {word} {span(after, spec)}", direction

    trts_text, trts_direction = move(0, 2, ".4f")
    coverage_text, coverage_direction = move(1, 3, ".3f")
    text = (
        f"由 {knob_text('w', unsharp)} 到主表的 {knob_text('w', w_main)}，{len(quads)} 個擴散設定的 TRTS 由 {trts_text}、"
        f"coverage 由 {coverage_text}（種子平均的範圍）"
    )
    return text, trts_direction > 0 and coverage_direction < 0


def unsharpened_body(cells: list[dict], w_main: float) -> list[str]:
    """`main_table.md` 的第二張表：每個家族在自己旋鈕的恆等值上（§4.10），讀法那一行由數字算出。"""
    rows = unsharpened_rows(cells)
    unsharp_w = knob_text("w", unsharpened_knob_value("w"))
    lines = [
        "## 未銳利化操作點",
        "",
        f"每個家族在自己旋鈕的恆等值上（plan.md §4.2）：擴散設定 {unsharp_w}（不做 CFG）、"
        f"E 與 C-link {knob_text('tau', unsharpened_knob_value('tau'))}（模型自己的先驗）、",
        f"F 與 F0 {knob_text('psi', unsharpened_knob_value('psi'))}（不截斷）。主表的擴散列在 {knob_text('w', w_main)} 是銳利化過的點，"
        "與 F 的 ψ = ∞ 不是同一種操作點；",
        "這張表把所有家族放回各自的未銳利化點，E 與 F 的列與主表相同。C-link 的 prior 格是無條件的，沒有 TSTR／TRTS。",
        "",
        "| 設定 | 旋鈕 | " + " | ".join(t for t, _, _ in MAIN_COLUMNS) + " |",
        "|---" * (2 + len(MAIN_COLUMNS)) + "|",
    ]
    for row in rows:
        knob = knob_text(row["knob"], row["knob_value"])
        if row["n"] == 0:
            lines.append(f"| {row['label']} | {knob} | " + " | ".join(["—"] * len(MAIN_COLUMNS)) + " |")
            continue
        cells_out = [f"{row['label']} (n={row['n']})", knob]
        for title, _, spec in MAIN_COLUMNS:
            cells_out.append(format_pm(*row["metrics"][title], spec))
        lines.append("| " + " | ".join(cells_out) + " |")
    refs = "Dhariwal & Nichol 2021 §4；Stein et al. 2023"
    shift = sharpening_shift_text(cells, w_main)
    if shift is None:
        lines += ["", f"讀法：擴散設定在 {unsharp_w} 的格位尚未評估，變化量待補；預期是銳利化讓類別更忠實、但更不多樣（{refs}）。"]
    elif shift[1]:
        lines += ["", f"讀法：{shift[0]}——銳利化讓類別更忠實、但更不多樣（{refs}）。"]
    else:
        lines += ["", f"讀法：{shift[0]}——與「類別更忠實、但更不多樣」（{refs}）的預期不完全一致，逐設定看上表。"]
    return lines


def write_unsharpened_csv(rows: list[dict]) -> Path:
    """機器可讀的未銳利化操作點表（§4.10）：指標欄與 `main_table.csv` 相同，沒有 `w` 與效率欄。"""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    header = ["label", "model", "sampler", "steps", "knob", "knob_value", "n_seeds"]
    for title, _, _ in MAIN_COLUMNS:
        header += [f"{CSV_KEYS[title]}_mean", f"{CSV_KEYS[title]}_std"]
    path = TABLES_DIR / "unsharpened.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            knob_value = "inf" if row["knob_value"] == float("inf") else row["knob_value"]
            line = [row["label"], row["model"], row["sampler"], row["steps"], row["knob"], knob_value, row["n"]]
            for title, _, _ in MAIN_COLUMNS:
                mean, std = row["metrics"][title]
                line += ["" if mean is None else mean, "" if std is None else std]
            writer.writerow(line)
    return path


def write_main_table_csv(rows: list[dict], w_main: float) -> Path:
    """機器可讀的主表（§5 Phase 6 任務 5）。

    mean 與 std 分成兩欄，而不是像 `.md` 那樣寫成一個 "0.9727 ± 0.0007" 字串：
    這份檔案的用途是被讀進去畫圖或做統計，一個帶 ± 的字串等於要下游再解析一次。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    # `w` 只對擴散設定有值（與 cell JSON 同一個約定）；`knob`／`knob_value` 對每一列都有，ψ = ∞ 寫 `inf`。
    header = ["label", "model", "sampler", "steps", "w", "knob", "knob_value", "n_seeds"]
    for title, _, _ in MAIN_COLUMNS:
        header += [f"{CSV_KEYS[title]}_mean", f"{CSV_KEYS[title]}_std"]
    header += [CSV_KEYS[title] for title, _, _ in MAIN_SINGLE]

    path = TABLES_DIR / "main_table.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            knob_value = "inf" if row["knob_value"] == float("inf") else row["knob_value"]
            line = [row["label"], row["model"], row["sampler"], row["steps"],
                    w_main if row["knob"] == "w" else "", row["knob"], knob_value, row["n"]]
            for title, _, _ in MAIN_COLUMNS:
                mean, std = row["metrics"][title]
                line += ["" if mean is None else mean, "" if std is None else std]
            line += ["" if row["single"][t] is None else row["single"][t] for t, _, _ in MAIN_SINGLE]
            writer.writerow(line)
    return path


def main_table_grid(rows: list[dict], columns=None, single=None, footer_rows=None) -> list[str]:
    """主表的表格本體（標題列加每一列），不含說明與參考列。

    獨立成一個函式，是因為 CIFAR-10 的研究與主資料集目錄（`write_study_main_table`）要用同樣的欄位
    再畫一張未銳利化操作點的表（擴散設定在 w = 1 的那幾列）；再呼叫一次 `main_table_body` 會把說明段與整組參考列重印一遍。
    """
    columns = MAIN_COLUMNS if columns is None else columns
    single = MAIN_SINGLE if single is None else single
    lines = [
        "| 設定 | 旋鈕 | " + " | ".join(t for t, _, _ in columns)
        + (" | " + " | ".join(t for t, _, _ in single) if single else "") + " |",
        "|---" * (2 + len(columns) + len(single)) + "|",
    ]
    for row in rows:
        knob = knob_text(row["knob"], row["knob_value"])
        if row["n"] == 0:
            lines.append(f"| {row['label']} | {knob} | " + " | ".join(["—"] * (len(columns) + len(single))) + " |")
            continue
        cells_out = [f"{row['label']} (n={row['n']})", knob]
        for title, _, spec in columns:
            cells_out.append(format_pm(*row["metrics"][title], spec))
        for title, _, fmt in single:
            value = row["single"][title]
            cells_out.append(format_single(fmt, value) if value is not None else "—")
        lines.append("| " + " | ".join(cells_out) + " |")
    for footer in footer_rows or []:
        lines.append("| " + " | ".join(footer) + " |")
    return lines


def main_table_body(cells: list[dict], w_main: float, evaluation=None, table_rows=None, unsharpened: bool = True,
                    columns=None, footer_rows=None) -> list[str]:
    """主表的內文（說明、表格、參考列），不含標題。

    `main_table.md` 與 README 的主表區塊都由這裡產生，兩邊因此不可能長出不同的數字
    （§2.2 第 10 條：README 的結果數字只能由 aggregate.py 從 results/ 產生）。
    """
    columns = MAIN_COLUMNS if columns is None else columns
    single = MAIN_SINGLE
    rows = main_table_rows(cells, w_main, evaluation, table_rows, columns)
    tau_main, psi_main = main_knob_value("tau", evaluation), main_knob_value("psi", evaluation)
    # 列組裡有 VAE／GAN（旋鈕不是 w）才講三個旋鈕與家族的尺度；只含擴散設定的列組不提不存在的列。
    # 目前三個呼叫端（MNIST、研究、主資料集）的列組都含 E 與 F。
    has_families = any(
        KNOB_BY_SAMPLER[sampler] != "w" for _, _, sampler, _ in (table_rows if table_rows is not None else MAIN_TABLE_ROWS)
    )

    lines = ["數字為三個訓練種子的 mean ± std；只有一個種子時不顯示 ±。"]
    if has_families:
        lines += [
            f"擴散設定在 {knob_text('w', w_main)} 上；E（VAE）在 {knob_text('tau', tau_main)}、"
            f"F（GAN）在 {knob_text('psi', psi_main)}（不截斷）上，各是自己家族的未銳利化點。",
            "三個旋鈕的值不互相比較，比較的是同一套協定下的指標（plan.md §4.2）；E、F 與擴散模型",
            "不配平參數量，是各自家族的典型規模（§1.2）；訓練預算則相同（§4.5）。",
        ]
    else:
        lines += [f"每一列都在 {knob_text('w', w_main)} 上，訓練預算相同（§4.5）。"]
    lines += [
        "",
        f"指標的注意事項（plan.md §4.7 第 3 項）：FD 與 PRDC 量在本專案自己訓練的 {judge_dataset_name()} 分類器的",
        "256 維特徵空間裡，只在本專案內部可比，**不能**與論文的 Inception-FID 或 DINO 數字比較。",
        "`mem_rate` 稱為 train-set proximity rate：CFG 的 w 越大，樣本越靠近訓練集的密集區，",
        "所以它會隨 w 上升，原因與抄襲無關（§4.7 第 4 項）。",
        "",
    ]
    lines += main_table_grid(rows, columns, single, footer_rows)

    # `unsharpened=False`：CIFAR-10 的研究與主資料集目錄用自己的擴散設定列組畫未銳利化的表，不要這裡這張 MNIST 列組的。
    if unsharpened:
        lines += [""] + unsharpened_body(cells, w_main)
    lines += ["", "## 參考列", ""]
    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    if ceiling_path.exists():
        ref = read_json(ceiling_path)
        lines.append(
            f"- 真實天花板（同一套 TSTR 配方跑在真實訓練子集上，索引 0/1/2）："
            f"**{format_pm(ref.get('accuracy_mean'), ref.get('accuracy_std'))}**"
        )
        lines.append(f"- judge 在真實測試集上：**{num(ref.get('judge_test_accuracy'))}**")
        rvr = ref.get("real_vs_real") or {}
        if rvr:
            lines.append(
                f"- real-vs-real（{rvr.get('n_per_side')} 對真實測試集）：FD **{num(rvr.get('fd'), '.2f')}**、"
                f"density {num(dig(rvr, 'prdc.density'), '.3f')}、coverage {num(dig(rvr, 'prdc.coverage'), '.3f')}"
                f" —— 這是與格位同規模的有限樣本地板"
            )
    else:
        lines.append("- 尚未產生（`reference.py --ceiling`）。")

    sanity_path = REFERENCE_DIR / "metric_sanity.json"
    if sanity_path.exists():
        s = read_json(sanity_path)
        lines.append(
            f"- metric sanity：測試集兩半的 FD {num(s.get('fd_real_vs_real_halves'), '.2f')}、"
            f"雜訊對真實 {num(s.get('fd_noise_vs_real'), '.1f')}、"
            f"τ_mem {num(s.get('tau'), '.4f')}、null rate {num(s.get('null_rate'), '.4f')}"
        )

    # E 家族的兩個參考數字（§4.7；`reference.py --binarise`）：E 在二值化的資料上訓練，
    # 這兩行把「資料表示法本身」在 judge 空間與 TSTR 上造成的偏差量出來，E 的數字才有刻度。
    shift_path = REFERENCE_DIR / "binarise_shift.json"
    if shift_path.exists():
        b = read_json(shift_path)
        lines.append(
            f"- 動態二值化的真實測試集對灰階真實測試集（E 家族在 judge 空間的域偏移地板）："
            f"FD **{num(b.get('fd'), '.2f')}**、density {num(dig(b, 'prdc.density'), '.3f')}、"
            f"coverage {num(dig(b, 'prdc.coverage'), '.3f')}、judge 讀二值化影像 {num(b.get('judge_accuracy'))}"
        )
    binarise_ceiling_path = REFERENCE_DIR / "binarise_ceiling.json"
    if binarise_ceiling_path.exists():
        c = read_json(binarise_ceiling_path)
        gap = c.get("gap_pp")
        lines.append(
            f"- 二值化真實訓練影像的 TSTR 天花板（每類 1000 張，索引 0/1/2）："
            f"**{format_pm(c.get('accuracy_mean'), c.get('accuracy_std'))}**"
            + (f"，與灰階天花板差 {gap:+.2f} pp" if gap is not None else "")
        )

    # judge 空間對模糊的反應（`reference.py --blur`）：VAE 的 density 要對著這一列讀（CHANGELOG 2026-09-14-27）
    blur_path = REFERENCE_DIR / "blur_shift.json"
    if blur_path.exists():
        by_sigma = {row.get("sigma"): row for row in read_json(blur_path).get("rows", [])}
        clean, blurred = by_sigma.get(0.0), by_sigma.get(0.5)
        if clean and blurred:
            def prdc_text(row: dict) -> str:
                p = row.get("prdc") or {}
                return (f"precision {num(p.get('precision'), '.3f')}、recall {num(p.get('recall'), '.3f')}、"
                        f"density {num(p.get('density'), '.3f')}、coverage {num(p.get('coverage'), '.3f')}")

            c, b = clean.get("prdc") or {}, blurred.get("prdc") or {}
            rewards_blur = all(k in c and k in b for k in ("density", "precision", "recall")) and (
                b["density"] > c["density"] and b["precision"] > c["precision"] and b["recall"] < c["recall"]
            )
            lines.append(
                f"- 真實測試集一半對另一半（`blur_shift.json`）：原樣 {prdc_text(clean)}；高斯模糊 σ = 0.5 像素 {prdc_text(blurred)}"
                + ("——judge 空間的 density 與 precision 隨模糊上升、recall 下降，模糊的樣本（例如 VAE）的 density 要對著這一列讀"
                   if rewards_blur else "")
            )

    return lines


def write_main_table(cells: list[dict], w_main: float, evaluation=None) -> tuple[Path, Path]:
    """五個擴散設定在 `w_main` 上、E 與 F 在各自旋鈕主值上的比較，數字是三個種子的 mean ± std（§4.7）。

    只納入 `valid` 的格位。參考列（真實天花板、judge、real-vs-real）附在最後——
    沒有它們，TSTR 的絕對數字沒有刻度。回傳 (`.md`, `.csv`) 兩份路徑。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    title = (
        f"# 主表（擴散設定 {knob_text('w', w_main)}；E {knob_text('tau', main_knob_value('tau', evaluation))}、"
        f"F {knob_text('psi', main_knob_value('psi', evaluation))}）"
    )
    lines = [title, ""] + main_table_body(cells, w_main, evaluation)
    path = TABLES_DIR / "main_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, write_main_table_csv(main_table_rows(cells, w_main, evaluation), w_main)


README_PATH = Path("README.md")


def measured_time_lines(cells: list[dict]) -> list[str]:
    """復現指南的實測時間，每一項都來自 results/ 裡記錄的秒數並寫明來源（§5 Phase 7 任務 4）。

    評估時間只在 `end_timestamp` 蓋在評估之後的格位裡算得出來（`-74` 之前寫出的 JSON
    把它蓋在評估之前）：逐格算 end − start − 生成秒數，中位數不到 5 秒就代表那批 JSON
    沒有記到評估——那就直說沒有，不印一個假的小數字。
    """

    def hours(seconds: float) -> str:
        return f"{seconds / 3600:.2f} GPU-小時"

    train_total, train_count, ae_seconds = 0.0, 0, None
    for path in sorted(TRAIN_RESULTS_DIR.glob("*.json")) if TRAIN_RESULTS_DIR.exists() else []:
        data = read_json(path)
        if data.get("model") and data.get("total_seconds"):
            train_total += data["total_seconds"]
            train_count += 1
        elif path.stem == "ae_s0":
            # 軸向 C 與 C-link 的自編碼器；Phase 9 的 `ae_s1` 是穩健性空間，不算進生成網路的時數
            ae_seconds = data.get("ae_train_seconds")
    judge_path = REFERENCE_DIR / "judge.json"
    judge_seconds = read_json(judge_path).get("train_seconds") if judge_path.exists() else None

    good = valid_cells(cells)
    generation = sum(dig(c, "generation.generation_seconds") or 0.0 for c in good)
    evaluation = []
    for c in good:
        start, end = dig(c, "metadata.start_timestamp"), dig(c, "metadata.end_timestamp")
        try:
            elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        except (TypeError, ValueError):
            continue
        seconds = elapsed - (dig(c, "generation.generation_seconds") or 0.0)
        # `-74` 之前寫出的 JSON 把 end_timestamp 蓋在評估之前，算出來是零上下；只算真的記到評估的格位，
        # Phase 8 的格位都記到了，不能因為 108 格的舊 JSON 沒記到就整批說沒有。
        if seconds >= 5.0:
            evaluation.append(seconds)
    evaluation_recorded = bool(evaluation)
    unrecorded = len(good) - len(evaluation)

    lines = [
        # 「生成網路」而不是「擴散網路」：Phase 8 起 `results/train/` 也有 VAE 與 GAN 的摘要。
        f"- 訓練 {train_count} 個生成網路：{hours(train_total)}"
        "（`results/train/*.json` 的 `total_seconds` 加總，不含訓練途中的快照取樣）"
    ]
    if ae_seconds is not None:
        lines.append(f"- 自編碼器 `ae_s0`：{hours(ae_seconds)}（`results/train/ae_s0.json`）")
    if judge_seconds is not None:
        lines.append(f"- judge：{judge_seconds:.0f} 秒（`results/reference/judge.json`）")
    lines.append(
        f"- 矩陣 {len(good)} 格的生成：{hours(generation)}（各格 `generation.generation_seconds` 加總）"
    )
    if evaluation_recorded:
        lines.append(
            f"- 矩陣 {len(evaluation)} 格的評估：{hours(sum(evaluation))}（各格 end − start 減去生成秒數）"
            + (
                f"；其餘 {unrecorded} 格的 JSON 在 CHANGELOG `-74` 修正前寫出、沒有評估時間，執行日誌的量測見 `-72`"
                if unrecorded else ""
            )
        )
    else:
        lines.append(
            "- 矩陣的評估時間：這批 JSON 的 `end_timestamp` 蓋在評估之前（CHANGELOG `-74` 修正前寫出），"
            "不在此計算；執行日誌的量測見 CHANGELOG `-72`"
        )
    total = (
        train_total + (ae_seconds or 0.0) + (judge_seconds or 0.0) + generation
        + (sum(evaluation) if evaluation_recorded else 0.0)
    )
    lines.append(
        f"- 以上合計：**{hours(total)}**，只含上面列出的項目；消融矩陣、變體網路、似然、穩健性重打分、"
        "未計時的 reference 其餘部分與圖表另計，各 phase 的時數在 CHANGELOG 的 `audit` 條目"
    )
    # Phase 10（§4.7 第 5 項）：這些秒數是實際經過的時間，同一時段別的程式佔用機器也算在裡面。
    lines.append(
        "- 以上的秒數都是 wall-clock，含同一時段其他程式對 GPU 與 CPU 的佔用；各配方不受佔用影響的訓練 FLOPs "
        "與受控短跑的估計在 `results/tables/train_cost.md`（Phase 10）"
    )
    return lines


def write_readme_blocks(
    cells: list[dict], w_main: float, readme: Path = README_PATH, evaluation=None
) -> int:
    """把 README 標記區塊之間的內容換成由 results/ 產生的文字；回傳更新的區塊數。

    §2.2 第 10 條：README 不能帶任何不是 aggregate.py 從 results/ 產生的結果數字。
    做法是 README 只留 `<!-- aggregate:NAME -->` … `<!-- /aggregate:NAME -->` 的標記，
    每次彙整都重寫中間；標記外的文字一律不動。沒有標記（例如冒煙測試的暫存目錄）
    或沒有這個檔案，就什麼都不做。
    """
    if not readme.exists():
        return 0
    text = readme.read_text(encoding="utf-8")
    blocks = {
        "main-table": main_table_body(cells, w_main, evaluation),
        "measured-time": measured_time_lines(cells),
    }
    updated = 0
    for name, lines in blocks.items():
        start, end = f"<!-- aggregate:{name} -->", f"<!-- /aggregate:{name} -->"
        i, j = text.find(start), text.find(end)
        if i < 0 or j < i:
            continue
        text = text[: i + len(start)] + "\n" + "\n".join(lines) + "\n" + text[j:]
        updated += 1
    if updated:
        readme.write_text(text, encoding="utf-8")
    return updated


# --------------------------------------------------------------------------------------
# F 系列：只從 results/ 的 JSON 畫（plan.md §4.10）
# --------------------------------------------------------------------------------------

# 五個主設定的線條樣式。順序與 MAIN_CONFIGURATIONS 一致，讓每張圖的顏色對應同一個設定。
SERIES_STYLE = {
    "baseline": ("#1f77b4", "o"),
    "A: ddim50": ("#d62728", "s"),
    "B: euler50": ("#2ca02c", "^"),
    "C: latent": ("#9467bd", "D"),
    "D: DiT": ("#ff7f0e", "v"),
    # 主資料集目錄的標籤帶取樣器（`CIFAR10_PRIMARY_MAIN_CONFIGURATIONS`）；同一個設定沿用同一個顏色與標記。
    "baseline: ancestral1000": ("#1f77b4", "o"),
    "C: latent ddim50": ("#9467bd", "D"),
    "D: DiT ddim50": ("#ff7f0e", "v"),
}

# F3 依模型分標記與顏色（§4.10）：顏色沿用 SERIES_STYLE 同一個模型的顏色，
# 基準與 DDIM 是同一組權重，所以是同一個模型、同一個標記，靠標籤分辨。
MODEL_STYLE = {
    "ddpm_unet_pixel": ("#1f77b4", "o"),
    "fm_unet_pixel": ("#2ca02c", "^"),
    "ddpm_unet_latent": ("#9467bd", "D"),
    "ddpm_dit_pixel": ("#ff7f0e", "v"),
    # Phase 8 的家族（F9／F10 用；F1–F8 不畫它們）
    "cvae_bern_pixel": ("#8c564b", "P"),
    "cgan_sn_pixel": ("#e377c2", "X"),
    "cgan_mlp2014_pixel": ("#7f7f7f", "x"),
    "ae_prior_latent": ("#17becf", "*"),
    # Phase 17 的三個組合配方（F3 與 F13 用）
    "fm_unet_latent": ("#17a589", "s"),
    "ddpm_dit_latent": ("#c0392b", "<"),
    "fm_dit_latent": ("#34495e", ">"),
    # Phase 18：patch 2 的潛空間 DiT（F3 與 F16 用）；預算探針只在 F16
    "ddpm_dit_latent_p2": ("#e67e22", "h"),
}
DEFAULT_STYLE = ("#7f7f7f", "x")

# PNG 內只放數字與 ASCII（規則 2）：matplotlib 的預設字型沒有中文字符。
DATASET_DISPLAY_NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10"}


def judge_dataset_name() -> str:
    """judge 是在哪個資料集上訓練的——說明文字裡的名字由標記檔決定，不寫死 MNIST（Phase 12）。"""
    name = run_marker().dataset
    return DATASET_DISPLAY_NAMES.get(name, name.upper())


CAPTION_CAVEAT = (
    "FD 與 PRDC 量在本專案自己訓練的分類器的 256 維特徵空間裡，"
    "只在本專案內部可比，不能與論文的 Inception-FID 或 DINO 數字比較（§4.7 第 3 項）。"
)


def valid_cells(cells: list[dict]) -> list[dict]:
    """只有 `valid` 的格位能進圖（§4.8）。"""
    return [c for c in cells if c.get("valid", True)]


def group_by_configuration(cells: list[dict]) -> dict:
    """把格位依「主設定標籤」分組，同一個 (設定, w) 下的多個種子聚在一起。"""
    groups: dict = {}
    for label, model, sampler, steps in main_configurations():
        for cell in cells:
            if (cell["model"], cell["sampler"], cell["steps"]) == (model, sampler, steps):
                groups.setdefault(label, {}).setdefault(cell["w"], []).append(cell)
    return groups


def seed_mean(cells: list[dict], path_: str) -> tuple[float | None, float | None]:
    """同一個設定的多個種子在某個欄位上的 (平均, 樣本標準差)；一個種子時標準差是 None。"""
    return mean_std([dig(c, path_) for c in cells])


def family_curve(
    cells: list[dict], model: str, sampler: str, w: float, path_: str
) -> list[tuple[int, float | None, float | None]]:
    """一個 (模型, 取樣器) 家族在 w 下逐步數的 (steps, 種子平均, 種子標準差)，步數遞增。

    同一個步數有每個種子各一格。以 `{steps: cell}` 收集會讓最後讀到的種子蓋掉前面的，而祖先取樣的參考線
    又取第一格——同一張圖裡混著兩個種子，圖本身看不出來。所以這裡明確地對種子取平均，與 F1 同一個做法。
    """
    by_steps: dict[int, list[dict]] = {}
    for cell in cells:
        if cell["model"] == model and cell["sampler"] == sampler and cell["w"] == w:
            by_steps.setdefault(cell["steps"], []).append(cell)
    return [(steps, *seed_mean(group, path_)) for steps, group in sorted(by_steps.items())]


def configuration_points(cells: list[dict], w: float) -> dict[tuple[str, str, int], list[dict]]:
    """w 下每個 (模型, 取樣器, 步數) 設定的格位。F3 每個設定畫一點（§4.10），不是每格一點。"""
    points: dict[tuple[str, str, int], list[dict]] = {}
    for cell in cells:
        if cell["w"] == w:
            points.setdefault((cell["model"], cell["sampler"], cell["steps"]), []).append(cell)
    return points


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", facecolor="white", dpi=160)
    plt.close(figure)
    return path


def reference_lines() -> dict:
    """真實天花板與 judge 的參考值；缺了就回空字典，圖照畫但不畫參考線。"""
    path = REFERENCE_DIR / "real_ceiling.json"
    if not path.exists():
        return {}
    ref = read_json(path)
    return {
        "ceiling": ref.get("accuracy_mean"),
        "judge": ref.get("judge_test_accuracy"),
        "real_vs_real_fd": dig(ref.get("real_vs_real") or {}, "fd"),
        "real_vs_real_n": dig(ref.get("real_vs_real") or {}, "n_per_side"),
    }


# F6 每一格用哪一個地板。DiT 與基準是同一個目標、同一個空間，所以共用——
# 那也是 F6 四格裡唯一一對水平可以直接比較的面板。
F6_FLOOR_KEY = {
    "ddpm_unet_pixel": "eps_pixel",
    "fm_unet_pixel": "velocity_pixel",
    "ddpm_unet_latent": "eps_latent",
    "ddpm_dit_pixel": "eps_pixel",
}


def make_f1(cells: list[dict]) -> dict | None:
    """F1：六個面板對 w。最後一個面板是泛化落差 train_accuracy − TSTR。

    落差自己就是一個診斷：TSTR 低而落差大，代表生成集合內部好學但與真實資料對不上
    （分布偏移）；TSTR 低而落差也小，代表生成集合本身就難學（雜訊或模糊）。
    只看 TSTR 分不出這兩種。
    """
    groups = group_by_configuration(valid_cells(cells))
    if not groups:
        return None
    panels = [
        ("TSTR", lambda c: dig(c, "tstr.accuracy")),
        ("TRTS", lambda c: dig(c, "trts.accuracy")),
        ("FD", lambda c: dig(c, "features.fd")),
        ("density", lambda c: dig(c, "features.prdc.density")),
        ("coverage", lambda c: dig(c, "features.prdc.coverage")),
        ("generalisation gap", lambda c: dig(c, "tstr.train_accuracy") - dig(c, "tstr.accuracy")),
    ]
    refs = reference_lines()
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, (title, getter) in zip(axes.flat, panels):
        for label, by_w in groups.items():
            colour, marker = SERIES_STYLE[label]
            ws = sorted(by_w)
            means, stds = [], []
            for w in ws:
                mean, std = mean_std([getter(c) for c in by_w[w]])
                means.append(mean)
                stds.append(std if std is not None else 0.0)
            axis.errorbar(ws, means, yerr=stds, label=label, color=colour, marker=marker,
                          capsize=3, linewidth=1.4, markersize=5)
        if title == "TSTR" and refs.get("ceiling"):
            axis.axhline(refs["ceiling"], color="#555", linestyle="--", linewidth=1,
                         label="real ceiling")
        if title == "TRTS" and refs.get("judge"):
            axis.axhline(refs["judge"], color="#555", linestyle="--", linewidth=1, label="judge")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("guidance weight w", fontsize=8)
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
    axes.flat[0].legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "guidance_sweep.png")
    return {
        "figure_id": "F1",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F1 guidance 掃描。六個面板對 w，誤差棒是三個訓練種子的標準差。" + protocol_caption() +
            "最後一個面板是泛化落差（train_accuracy − TSTR）：TSTR 低而落差大代表生成集合"
            "內部好學但與真實資料對不上（分布偏移），TSTR 低而落差也小代表生成集合本身就難學。"
            "只看 TSTR 分不出這兩種。" + CAPTION_CAVEAT
        ),
    }


def make_f2(cells: list[dict]) -> dict | None:
    """F2：三個面板對步數（對數橫軸）。軸向 A 的核心圖。

    第三個面板是每張影像的生成秒數——沒有它，「DDIM 掉了多少品質」就沒有對照的
    「換到了多少速度」，而那正是這個軸向唯一想回答的問題。
    """
    families = {
        "ddim (baseline weights)": ("ddpm_unet_pixel", "ddim"),
        "euler (flow matching)": ("fm_unet_pixel", "euler"),
    }
    good = valid_cells(cells)
    w_main = W_MAIN
    panels = [
        ("TSTR", "tstr.accuracy", False),
        ("FD", "features.fd", False),
        ("generation seconds per image", "efficiency.gen_seconds_per_image", True),
    ]
    drawn = False
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (title, path_, logy) in zip(axes, panels):
        for label, (model, sampler) in families.items():
            curve = family_curve(good, model, sampler, w_main, path_)
            if not curve:
                continue
            drawn = True
            axis.errorbar([steps for steps, _, _ in curve], [mean for _, mean, _ in curve],
                          yerr=[std or 0.0 for _, _, std in curve],
                          marker="o", label=label, linewidth=1.4, capsize=3)
        # 祖先取樣是水平參考：它沒有步數可掃，走的一定是完整的 T。同樣取種子的平均。
        ancestral = family_curve(good, "ddpm_unet_pixel", "ancestral", w_main, path_)
        if ancestral and title in ("TSTR", "FD"):
            axis.axhline(ancestral[0][1], color="#555", linestyle="--",
                         linewidth=1, label="ancestral-1000")
        axis.set_xscale("log")
        if logy:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("sampler steps", fontsize=8)
        axis.grid(alpha=0.3, which="both")
        axis.tick_params(labelsize=8)
    if not drawn:
        plt.close(figure)
        return None
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "steps.png")
    return {
        "figure_id": "F2",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F2 步數掃描（{knob_text('w', W_MAIN)}）。橫軸是取樣步數（對數）；點是三個訓練種子的平均、誤差棒是標準差，"
            "祖先取樣的參考線也是三個種子的平均。第三個面板是每張影像的生成秒數——"
            "沒有它，「DDIM 掉了多少品質」就沒有對照的「換到了多少速度」。"
            "Euler 與 DDIM 在相同步數下的差距**不能**歸因於目標函數本身："
            "目標、它導出的機率路徑與一階積分器是一起換掉的（§1.2 軸向 B）。" + CAPTION_CAVEAT
        ),
    }


def f3_points(cells: list[dict]) -> dict[tuple[str, str, int], list[dict]]:
    """F3 畫的設定：`w_main` 的每個 (模型, 取樣器, 步數)，去掉預算探針。

    探針（Phase 18 在主資料集目錄的兩個）只有一個種子、預算也不同，不是這張圖要比的設定；它們在 F16。
    """
    points = configuration_points(valid_cells(cells), W_MAIN)
    return {key: group for key, group in points.items()
            if not (key[0] in ALL_VARIANTS and ALL_VARIANTS[key[0]].resume_from)}


def make_f3(cells: list[dict]) -> dict | None:
    """F3：品質對計算。橫軸是每張影像的 GFLOPs（= 單次前向 × NFE）。

    這張圖回答「哪個技術用同樣的計算換到最多品質」——四個軸向的成本結構完全不同，
    只比品質或只比速度都會得到片面的結論。
    """
    points = f3_points(cells)
    if not points:
        return None
    refs = reference_lines()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, (title, path_) in zip(axes, [("TSTR", "tstr.accuracy"), ("FD", "features.fd")]):
        seen: set[str] = set()
        for (model, sampler, steps), group in sorted(points.items(), key=lambda kv: kv[0]):
            # 橫軸與主表的「GFLOPs/張」同一個定義：單次前向 × NFE，軸向 C 再加一次解碼器。
            gflops = per_image_gflops(group[0])
            mean, std = seed_mean(group, path_)
            colour, marker = MODEL_STYLE.get(model, DEFAULT_STYLE)
            axis.errorbar(gflops, mean, yerr=std or 0.0, marker=marker, color=colour,
                          markersize=6, capsize=3, linestyle="none", alpha=0.9,
                          label=model if model not in seen else "_nolegend_")
            seen.add(model)
            axis.annotate(f"{sampler}{steps}", (gflops, mean),
                          fontsize=6, xytext=(4, 3), textcoords="offset points")
        if title == "TSTR" and refs.get("ceiling"):
            axis.axhline(refs["ceiling"], color="#555", linestyle="--", linewidth=1,
                         label="real ceiling")
        axis.legend(fontsize=7)
        axis.set_xscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("GFLOPs per image (forward x NFE)", fontsize=8)
        axis.grid(alpha=0.3, which="both")
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "quality_vs_compute.png")
    return {
        "figure_id": "F3",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F3 品質對計算（{knob_text('w', W_MAIN)}）。每個設定一點：縱軸是三個訓練種子的平均、誤差棒是標準差，"
            "標記形狀代表模型，標籤是取樣器與步數。橫軸是每張影像的 GFLOPs，與主表同一個定義："
            "單次前向的 GFLOPs 乘以 NFE，軸向 C 再加一次解碼器。"
            "四個軸向的成本結構不同——潛空間讓單次前向便宜、DDIM 讓步數變少——"
            "只比品質或只比速度都會得到片面的結論。" + CAPTION_CAVEAT
        ),
    }


def make_f4(cells: list[dict]) -> dict | None:
    """F4：TSTR 與 TRTS 的混淆矩陣並排。

    兩列問的是不同的問題：TSTR 的矩陣顯示「用生成資料學到的分類器在真實資料上把什麼
    弄混」，TRTS 的顯示「模型被要求畫 c 時實際畫出了什麼」。後者才是生成端的錯誤。
    """
    good = [c for c in valid_cells(cells) if c["w"] == W_MAIN and c["train_seed"] == 0]
    labelled = [(label, next((c for c in good
                              if (c["model"], c["sampler"], c["steps"]) == (m, s, st)), None))
                for label, m, s, st in main_configurations()]
    present = [(label, cell) for label, cell in labelled if cell is not None]
    if not present:
        return None

    figure, axes = plt.subplots(2, len(present), figsize=(2.6 * len(present) + 1, 5.8),
                                squeeze=False)
    for column, (label, cell) in enumerate(present):
        for row, key in enumerate(("tstr", "trts")):
            axis = axes[row][column]
            matrix = torch.tensor(cell[key]["confusion"], dtype=torch.float64)
            normalised = matrix / matrix.sum(dim=1, keepdim=True).clamp_min(1)
            axis.imshow(normalised, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            for i in range(10):
                for j in range(10):
                    value = float(normalised[i, j])
                    if value >= 0.01:
                        axis.text(j, i, f"{value * 100:.0f}", ha="center", va="center",
                                  fontsize=4.5, color="white" if value > 0.5 else "black")
            axis.set_xticks(range(10))
            axis.set_yticks(range(10))
            axis.tick_params(labelsize=5, length=0)
            if row == 0:
                axis.set_title(label, fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{key.upper()}\n(rows = true/asked)", fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "confusion.png")
    return {
        "figure_id": "F4",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F4 混淆矩陣（{knob_text('w', W_MAIN)}，種子 0），列已正規化，格內是百分比（≥ 1% 才標）。"
            "上排 TSTR：用生成資料訓練的分類器在真實測試集上把什麼弄混。"
            "下排 TRTS：模型被要求畫某個類別時，judge 實際讀成了什麼——"
            "**列是要求的類別、行是 judge 的判斷**，所以「叫它畫某一類卻被讀成另一類」有固定的位置。"
            "只有下排是生成端的錯誤。"
        ),
    }


def make_f5(cells: list[dict]) -> dict | None:
    """F5：逐類的 TSTR 與 TRTS 長條圖。

    整體準確率會把「某一類特別差」平均掉。每個資料集都有本來就容易混的幾類（MNIST 的 4／9 與 3／5／8），
    逐類看才知道生成器是全面均勻地差一點，還是壞在特定幾類。
    """
    groups = group_by_configuration(valid_cells(cells))
    if not groups:
        return None
    refs = REFERENCE_DIR / "judge.json"
    judge_per_class = read_json(refs)["test_per_class"] if refs.exists() else None
    # 真實天花板的逐類值：三次抽樣（索引 0/1/2）的平均，與整體天花板同一個來源。
    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    ceiling_runs = (read_json(ceiling_path).get("runs") or []) if ceiling_path.exists() else []
    ceiling_per_class = (
        [mean_std([run["per_class"][k] for run in ceiling_runs])[0] for k in range(10)]
        if ceiling_runs else None
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    width = 0.8 / max(len(groups), 1)
    for axis, (title, key) in zip(axes, [("TSTR", "tstr"), ("TRTS", "trts")]):
        for offset, (label, by_w) in enumerate(groups.items()):
            cells_at_main = by_w.get(W_MAIN, [])
            if not cells_at_main:
                continue
            per_class = [
                mean_std([c[key]["per_class"][k] for c in cells_at_main])[0] for k in range(10)
            ]
            colour, _ = SERIES_STYLE[label]
            axis.bar([k + offset * width - 0.4 for k in range(10)], per_class,
                     width=width, label=label, color=colour, alpha=0.85)
        # 每個面板放自己的參考（§4.7）：TSTR 對真實天花板，TRTS 對 judge 在真實測試集上的準確率。
        markers, marker_label = (
            (ceiling_per_class, "real ceiling") if key == "tstr" else (judge_per_class, "judge on real")
        )
        if markers is not None:
            axis.scatter(range(10), markers, marker="_", s=140, color="#333",
                         label=marker_label, zorder=5)
        axis.set_title(f"{title} per class (w = {W_MAIN:g})", fontsize=10)
        axis.set_xticks(range(10))
        axis.set_xlabel("class", fontsize=8)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3, axis="y")
        axis.tick_params(labelsize=8)
    for axis in axes:
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "per_class.png")
    return {
        "figure_id": "F5",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F5 逐類準確率（{knob_text('w', W_MAIN)}），長條是各設定三個種子的平均；橫槓在 TSTR 面板是真實天花板的"
            "逐類值（三次抽樣的平均），在 TRTS 面板是 judge 在真實測試集上的逐類值。"
            "整體準確率會把「某一類特別差」平均掉；每個資料集都有本來就容易混的幾類，"
            "逐類看才知道生成器是全面均勻地差一點，還是壞在特定幾類。"
        ),
    }


def make_f6(cells: list[dict]) -> dict | None:
    """F6：四個模型的損失曲線，每格一條自己的地板虛線。

    這張圖唯一容易被誤讀的地方就是**跨格比水平**。四個面板是四個不同的訓練目標，
    數值大小反映的是目標本身的尺度，不是模型好壞。地板把每一格換算成同一把尺：
    模型損失除以自己的地板，量的是「這個目標在邊際統計之外還剩多少結構可學」。
    逐座標恰為 N(0, 1) 的目標，再完美的模型也停在 100 %。

    y 軸取對數，因為要比的是收斂**形狀**；取對數之後「佔地板的幾成」在圖上就是
    曲線與虛線之間的固定垂直距離，一眼可比。
    """
    runs: dict[str, list[dict]] = {}
    for path in sorted(TRAIN_RESULTS_DIR.glob("*.json")) if TRAIN_RESULTS_DIR.exists() else []:
        data = read_json(path)
        model = data.get("model")
        if model and data.get("loss_curve"):
            runs.setdefault(model, []).append(data)
    if not runs:
        return None

    floors = read_json(REFERENCE_DIR / "loss_floors.json") if (REFERENCE_DIR / "loss_floors.json").exists() else {}
    ratios: dict[str, float] = {}

    # F6 只畫四個擴散網路：地板（§4.8 的 loss_floors）只對 ε 與速度目標有定義，
    # Phase 8 的 VAE 與 GAN 沒有內容盲地板，它們的損失曲線不在這張圖裡（§4.10）。
    figure, axes = plt.subplots(1, len(DIFFUSION_MODELS), figsize=(16, 3.6))
    for axis, model in zip(axes, DIFFUSION_MODELS):
        axis.set_title(model, fontsize=9)
        axis.set_xlabel("optimiser step", fontsize=8)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.3, which="both")
        model_runs = runs.get(model, [])
        if not model_runs:
            axis.text(0.5, 0.5, "not trained", ha="center", va="center",
                      fontsize=9, color="#888", transform=axis.transAxes)
            axis.set_xticks([])
            axis.set_yticks([])
            continue
        for data in sorted(model_runs, key=lambda d: d.get("train_seed", 0)):
            curve = data["loss_curve"]
            stride = data.get("loss_curve_stride", 1)
            axis.plot([(i + 1) * stride for i in range(len(curve))], curve,
                      linewidth=1.2, label=f"seed {data.get('train_seed')}")
        axis.set_yscale("log")
        floor = dig(floors, f"{F6_FLOOR_KEY[model]}.floor") if floors else None
        if floor:
            axis.axhline(floor, color="#c33", linestyle="--", linewidth=1.2)
            best = min(d.get("last_epoch_mean_loss") or float("inf") for d in model_runs)
            if best != float("inf"):
                ratios[model] = best / floor
        axis.legend(fontsize=7)
    axes[0].set_ylabel("training loss (log)", fontsize=8)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "loss_curves.png")

    floor_text = (
        "四條虛線是各格的**內容盲地板**："
        f"ε／像素 {num(dig(floors, 'eps_pixel.floor'))}、"
        f"ε／潛空間 {num(dig(floors, 'eps_latent.floor'))}、"
        f"velocity／像素 {num(dig(floors, 'velocity_pixel.floor'))}"
        "（DiT 與基準共用同一個地板）。地板的定義是：只知道每個座標的邊際均值與變異數、"
        "且對 x_t 線性的最佳預測子，其 MSE 對座標與 t 取平均。"
        if floors else
        "地板虛線要等 `scripts/reference.py --floors` 跑過才畫得出來。"
    )
    ratio_text = (
        "各模型最後一個 epoch 的損失佔自己地板的比例："
        + "、".join(f"{model} {ratio:.0%}" for model, ratio in ratios.items()) + "。"
        if ratios else ""
    )
    constant = dig(floors, "eps_pixel.constant_fraction")
    variance = dig(floors, "eps_pixel.per_coordinate_variance_mean")
    pixel_floor, latent_floor = dig(floors, "eps_pixel.floor"), dig(floors, "eps_latent.floor")
    # 潛空間那一句只在潛空間的地板確實較高時才說（兩個資料集都是如此，但這是量出來的，不是定理）。
    latent_text = (
        "而 KL 正規化刻意把潛碼推向 N(0, I)，等於移除了讓 ε 可預測的結構，"
        "所以潛空間的地板反而更高。"
        if pixel_floor is not None and latent_floor is not None and latent_floor > pixel_floor else ""
    )
    if constant is not None and constant > 0:
        # MNIST：背景恆為 −1 的座標佔了一大塊，地板在那裡恰為 0。這一支的字句與 v1.3 的頁相同。
        why_text = (
            f"像素空間有 {constant:.1%} 的座標在訓練集上是常數，那裡的 ε 可以由 x_t 精確反解、"
            f"地板恰好是 0，這就是像素 ε 地板遠低於 mean(ᾱ)（{num(dig(floors, 'mean_alpha_bar'))}）的原因；"
            "而 KL 正規化刻意把潛碼推向 N(0, I)，等於移除了讓 ε 可預測的結構，"
            "所以潛空間的地板反而更高。"
        )
    elif variance is not None:
        # 沒有常數座標的資料集（CIFAR-10）：地板低於 mean(ᾱ) 是因為像素的逐座標變異數小於 1——
        # 單一座標的地板是 E_t[ᾱσ²/(ᾱσ² + 1 − ᾱ)]，σ² = 1 時才等於 mean(ᾱ)，σ² 越小越低（常數座標是 σ² = 0 的極端）。
        why_text = (
            f"像素座標在訓練集上的變異數平均是 {num(variance)}，小於 1：資料的變異數越小，ε 越容易由 x_t 線性反解，"
            f"這就是像素 ε 地板低於 mean(ᾱ)（{num(dig(floors, 'mean_alpha_bar'))}）的原因"
            + ("；" + latent_text if latent_text else "。")
        )
    else:
        why_text = ""
    return {
        "figure_id": "F6",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F6 訓練損失曲線，一個模型一格、一個種子一條。"
            "**只比同一格內的收斂形狀，不要比跨格的水平**——面板之間的訓練目標或操作空間不同。"
            + floor_text + ratio_text
            + "**這個比值量的是目標在邊際統計之外還剩多少結構可學，不是模型品質**："
            "逐座標恰為 N(0, 1) 的目標，再完美的模型也停在 100 %。"
            "水平只在目標與操作空間都相同的面板之間可比，也就是基準與 DiT 這一對。"
            + why_text
        ),
    }


def make_f7(cells: list[dict]) -> dict | None:
    """F7：生成集合到訓練集的最近鄰距離直方圖，疊在真實資料的 null 分布上。

    `mem_rate` 只是一個比例，它分不出「少數幾張近似複製」與「整個分布往訓練集偏移」。
    直方圖分得出：前者是左尾多了一小撮，後者是整條分布往左平移。
    """
    # 五個主設定、種子 0（§4.10 F7）；步數家族的其餘格位不進這張圖。
    at_main = {(c["model"], c["sampler"], c["steps"]): c
               for c in valid_cells(cells) if c["w"] == W_MAIN and c["train_seed"] == 0}
    present = [(label, at_main[(m, s, st)]) for label, m, s, st in main_configurations()
               if (m, s, st) in at_main]
    if not present:
        return None
    sanity_path = REFERENCE_DIR / "metric_sanity.json"
    null_hist = read_json(sanity_path).get("null_hist") if sanity_path.exists() else None

    figure, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present) + 1, 3.4),
                                squeeze=False)
    for axis, (label, cell) in zip(axes[0], present):
        hist = cell["memorization"]["hist"]
        edges = [i * MEM_HIST_MAX / len(hist) for i in range(len(hist))]
        if null_hist:
            scale = sum(hist) / max(sum(null_hist), 1)
            axis.bar(edges, [v * scale for v in null_hist], width=MEM_HIST_MAX / len(hist),
                     color="#bbb", label="real test (null)", align="edge")
        axis.bar(edges, hist, width=MEM_HIST_MAX / len(hist), color="#1f77b4", alpha=0.7,
                 label="generated", align="edge")
        axis.axvline(cell["memorization"]["tau"], color="#d62728", linestyle="--", linewidth=1.2)
        axis.set_title(f"{label}\nmem_rate {cell['memorization']['mem_rate']:.4f}", fontsize=8)
        axis.set_xlabel("L2 to nearest training image", fontsize=7)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.3, axis="y")
    axes[0][0].legend(fontsize=6)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "memorization_hist.png")
    return {
        "figure_id": "F7",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F7 最近鄰距離分布（五個主設定，{knob_text('w', W_MAIN)}，種子 0）。灰色是真實測試影像的 null 分布（已依張數縮放），"
            "藍色是生成影像，紅色虛線是 τ_mem。`mem_rate` 只是紅線左邊的比例，"
            "它分不出「少數幾張近似複製」（左尾多一小撮）與「整個分布往訓練集偏移」（整條左移）——"
            "直方圖分得出。CFG 的 w 越大分布越往左，原因是樣本趨於典型樣貌而不是抄襲（§4.7 第 4 項）。"
        ),
    }


def make_f8(cells: list[dict]) -> dict | None:
    """F8：FD 的有限樣本地板隨 n 的變化。

    FD 對樣本數有系統性的正偏差：兩批**同分布**的真實資料，n 越小 FD 越高。
    所以「A 的 FD 比 B 高 2」只有在 2 明顯高於這條地板時才代表分布真的不同。
    """
    sanity_path = REFERENCE_DIR / "metric_sanity.json"
    if not sanity_path.exists():
        return None
    sanity = read_json(sanity_path)
    floor = sanity.get("fd_floor") or {}
    if not floor:
        return None

    ns = sorted(int(k) for k in floor)
    means = [floor[str(n)]["mean"] for n in ns]

    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.plot(ns, means, marker="o", color="#333", label="real vs real (test halves)")

    refs = reference_lines()
    if refs.get("real_vs_real_fd") is not None:
        axis.scatter([refs["real_vs_real_n"]], [refs["real_vs_real_fd"]], marker="*", s=160,
                     color="#d62728", zorder=5,
                     label=f"operating point n={refs['real_vs_real_n']} (train subset vs test)")

    # 五個主設定的 FD（§4.10 F8），三個種子的平均；顏色與 F1 的同一個設定一致。
    for label, by_w in group_by_configuration(valid_cells(cells)).items():
        at_main = by_w.get(W_MAIN, [])
        if not at_main:
            continue
        colour, _ = SERIES_STYLE[label]
        axis.axhline(seed_mean(at_main, "features.fd")[0], linestyle="--", linewidth=1,
                     alpha=0.8, color=colour, label=label)
    axis.set_xscale("log")
    axis.set_xlabel("n per side", fontsize=9)
    axis.set_ylabel("FD", fontsize=9)
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "fd_floor.png")
    return {
        "figure_id": "F8",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F8 FD 的有限樣本地板。黑線是兩批**同分布**的真實測試影像之間的 FD——"
            "它不是 0，而且 n 越小越高，這是 FD 的系統性正偏差。"
            "紅星是實際的操作點（n = 10,000，訓練子集對測試集），格位的 FD 就在那個規模上量的；"
            "§4.7 第 3 項指定的地板是這一點，不是 5,000 那一列（後者的偏差約為兩倍）。"
            f"虛線是五個主設定的 FD（{knob_text('w', W_MAIN)}，三個種子的平均）：只有明顯高出地板的差距才代表分布真的不同。" + CAPTION_CAVEAT
        ),
    }


# --------------------------------------------------------------------------------------
# Phase 8：跨家族的平面 F9／F10（plan.md §4.10）
# --------------------------------------------------------------------------------------

# 一次前向家族的樣式：同一個模型的兩個取樣器共用顏色、換標記。
FAMILY_SERIES = [
    ("E: VAE prior", "cvae_bern_pixel", "prior", "#8c564b", "P"),
    ("E: VAE gmm", "cvae_bern_pixel", "gmm", "#8c564b", "p"),
    ("F: GAN", "cgan_sn_pixel", "direct", "#e377c2", "X"),
    ("F0: MLP GAN 2014", "cgan_mlp2014_pixel", "direct", "#7f7f7f", "x"),
    ("C-link gauss", "ae_prior_latent", "gauss", "#17becf", "*"),
    ("C-link gmm", "ae_prior_latent", "gmm", "#17becf", "h"),
]
# CIFAR-10 的 E 是 §6 的變體（高斯似然，plan.md §4.4 的 Phase 11 段），格位的模型名不是 `cvae_bern_pixel`。
CIFAR10_E_MODEL = "cvae_bern_pixel_sigma"


def family_series_table() -> list[tuple[str, str, str, str, str]]:
    """F9／F10 的一次前向家族。主資料集目錄把 E 的兩條序列對到它在 CIFAR-10 的模型名（§4.10 的 Phase 13–16 段）；

    其餘目錄維持 `FAMILY_SERIES`：Phase 12 的目錄因此仍然畫不出 E（它追蹤中的圖就是那樣畫的，不跟著改）。
    """
    if not is_primary_directory():
        return FAMILY_SERIES
    return [
        (label, CIFAR10_E_MODEL if model == "cvae_bern_pixel" else model, sampler, colour, marker)
        for label, model, sampler, colour, marker in FAMILY_SERIES
    ]


def protocol_caption() -> str:
    """主資料集目錄的圖說要點名取樣器（§4.10）：跨整個 w 網格的線都是 50 步的確定性取樣器。其餘目錄回空字串。"""
    if not is_primary_directory():
        return ""
    return (
        "這個目錄的 w 網格走 50 步的確定性取樣器（plan.md §4.9 Phase 13 第 4 點）：A、C、D 三條是基準、潛空間與 DiT 權重上的 "
        f"DDIM-50，B 是 Flow Matching 的 Euler-50；baseline 那一條是基準權重的祖先取樣 1000 步，只有 {knob_text('w', 1.0)} 與 "
        f"{knob_text('w', W_MAIN)} 兩個點。"
    )


def _series_point(group: list[dict], y_path: str) -> dict | None:
    """一組同設定、不同種子的格位 → (coverage 的平均與 std, y 的平均與 std)；y 缺的（無條件格位）回 None。"""
    ys = [dig(c, y_path) for c in group]
    if any(y is None for y in ys):
        return None
    x_mean, x_std = seed_mean(group, "features.prdc.coverage")
    y_mean, y_std = mean_std(ys)
    return {"x": x_mean, "xerr": x_std or 0.0, "y": y_mean, "yerr": y_std or 0.0, "n": len(group)}


def family_series(cells: list[dict], y_path: str) -> list[dict]:
    """F9／F10 的序列：五個擴散設定沿 w_grid，E 沿 tau_grid，E 的 gmm，F 沿 psi_grid，F0，C-link 的 gauss／gmm。

    每個點是同一個旋鈕值的三個種子的平均（單種子的沒有誤差棒）；點旁標旋鈕值。
    無條件的 C-link `prior` 沒有 TSTR，`_series_point` 回 None 就略過（§4.10：兩張圖用同一組序列）。
    """
    good = valid_cells(cells)
    series: list[dict] = []
    for label, model, sampler, steps in main_configurations():
        by_value: dict[float, list[dict]] = {}
        for c in good:
            if (c["model"], c["sampler"], c["steps"]) == (model, sampler, steps):
                by_value.setdefault(c["w"], []).append(c)
        points = [(w, _series_point(by_value[w], y_path)) for w in sorted(by_value)]
        points = [(w, p) for w, p in points if p is not None]
        if points:
            colour, marker = SERIES_STYLE[label]
            series.append({"label": label, "knob": "w", "colour": colour, "marker": marker, "points": points})
    for label, model, sampler, colour, marker in family_series_table():
        by_value = {}
        for c in good:
            if c["model"] == model and c["sampler"] == sampler:
                by_value.setdefault(cell_knob(c)[1], []).append(c)
        points = [(v, _series_point(by_value[v], y_path)) for v in sorted(by_value)]
        points = [(v, p) for v, p in points if p is not None]
        if points:
            series.append({"label": label, "knob": KNOB_BY_SAMPLER[sampler], "colour": colour, "marker": marker, "points": points})
    return series


def _binarise_shift() -> dict | None:
    path = REFERENCE_DIR / "binarise_shift.json"
    return read_json(path) if path.exists() else None


def _plot_family_plane(cells: list[dict], *, y_path: str, y_label: str, file_name: str, figure_id: str,
                       mark_real_point: bool) -> dict | None:
    """F9 與 F10 共用的繪圖：橫軸 coverage、縱軸 `y_path`，每條序列一個家族沿自己的旋鈕走。

    兩張圖共用同一組序列與樣式，差別只在縱軸，這樣兩張圖上同一個點代表同一批格位。沒有任何序列就回 None。
    """
    series = family_series(cells, y_path)
    if not series:
        return None
    refs = reference_lines()
    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    rvr = (read_json(ceiling_path).get("real_vs_real") or {}) if ceiling_path.exists() else {}
    shift = _binarise_shift()

    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    for s in series:
        xs = [p["x"] for _, p in s["points"]]
        ys = [p["y"] for _, p in s["points"]]
        axis.errorbar(xs, ys, xerr=[p["xerr"] for _, p in s["points"]], yerr=[p["yerr"] for _, p in s["points"]],
                      color=s["colour"], marker=s["marker"], linestyle="-" if len(xs) > 1 else "none",
                      linewidth=1.0, markersize=6, capsize=2, alpha=0.9, label=s["label"])
        if len(xs) > 1:
            for value, p in s["points"]:
                axis.annotate(format_knob_value(value), (p["x"], p["y"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    if y_path == "tstr.accuracy" and refs.get("ceiling"):
        axis.axhline(refs["ceiling"], color="#555", linestyle="--", linewidth=1, label="real ceiling (TSTR)")
    if dig(rvr, "prdc.coverage") is not None:
        if mark_real_point and dig(rvr, "prdc.density") is not None:
            axis.scatter([rvr["prdc"]["coverage"]], [rvr["prdc"]["density"]], marker="*", s=180, color="#d62728",
                         zorder=6, label="real vs real (n=10,000)")
        else:
            axis.axvline(rvr["prdc"]["coverage"], color="#555", linestyle=":", linewidth=1, label="real vs real coverage")
    if shift is not None and dig(shift, "prdc.coverage") is not None:
        if mark_real_point and dig(shift, "prdc.density") is not None:
            axis.scatter([shift["prdc"]["coverage"]], [shift["prdc"]["density"]], marker="s", s=60,
                         facecolors="none", edgecolors="#8c564b", zorder=6, label="binarised real test")
        else:
            axis.axvline(shift["prdc"]["coverage"], color="#8c564b", linestyle=":", linewidth=1, label="binarised real test coverage")
    axis.set_xlabel("coverage (judge feature space, k=5)", fontsize=9)
    axis.set_ylabel(y_label, fontsize=9)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=6.5, ncol=2)
    axis.tick_params(labelsize=8)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / file_name)
    return {"figure_id": figure_id, "file": path.relative_to(FIGURES_DIR).as_posix(), "series": [s["label"] for s in series]}


def make_f9(cells: list[dict]) -> dict | None:
    """F9：coverage 對 TSTR 的跨家族平面。問的是三個旋鈕（w、τ、ψ）是否畫出同一條曲線。"""
    record = _plot_family_plane(cells, y_path="tstr.accuracy", y_label="TSTR",
                                file_name="coverage_tstr_all_families.png", figure_id="F9", mark_real_point=False)
    if record is None:
        return None
    shift = _binarise_shift()
    shift_text = (
        f"棕色點線是動態二值化的真實測試集對灰階測試集的 coverage（{shift['prdc']['coverage']:.3f}，`binarise_shift.json`）："
        f"E 在二值化的資料上訓練，輸出若真的是二值影像，coverage 就只能到這裡；E 的點高於它，說明解碼器均值留在灰階域。"
        if shift else ""
    )
    # 主資料集目錄沒有 F0（plan.md §6：CIFAR-10 不建），圖說不提它；並點名 w 網格的取樣器。其餘目錄的圖說一字不變。
    f0_text = "" if is_primary_directory() else "F0、"
    record["caption"] = (
        "F9 coverage 對 TSTR，所有家族在同一個平面上：五個擴散設定沿 w_grid、E 的 prior 沿 tau_grid、E 的 gmm、F 沿 psi_grid、" + f0_text +
        "C-link 的 gauss 與 gmm（無條件的 prior 沒有 TSTR，略）。" + protocol_caption() +
        "點是同一個旋鈕值的三個種子的平均、誤差棒是標準差，點旁的數字是旋鈕值；"
        "三個旋鈕的值不互相比較，比較的是它們畫出的曲線。灰色虛線是真實天花板、灰色點線是 real-vs-real 的 coverage。"
        + shift_text + CAPTION_CAVEAT
    )
    return record


def make_f10(cells: list[dict]) -> dict | None:
    """F10：coverage 對 density 的跨家族平面（§4.7 的 fidelity／diversity 平面）。"""
    record = _plot_family_plane(cells, y_path="features.prdc.density", y_label="density",
                                file_name="density_coverage_all_families.png", figure_id="F10", mark_real_point=True)
    if record is None:
        return None
    shift = _binarise_shift()
    shift_text = (
        f"空心方塊是動態二值化的真實測試集對灰階測試集的點（coverage {shift['prdc']['coverage']:.3f}、density {shift['prdc']['density']:.3f}），"
        "E 家族在 judge 空間的域偏移地板。" if shift else ""
    )
    record["caption"] = (
        "F10 coverage 對 density，與 F9 同一組序列。紅星是 real-vs-real（10,000 對 10,000）的操作點，格位的 PRDC 就在那個規模上量的。"
        "銳利化的方向是 w 往上、τ 與 ψ 往下；沿著每條曲線看 density 與 coverage 怎麼一起移動，曲線的形狀才是跨家族可比的東西。" + shift_text + CAPTION_CAVEAT
    )
    return record


PILOT_CELLS_FROM_STUDY = Path("..") / "cifar10" / "results" / "cells"


def make_f11(cells: list[dict]) -> dict | None:
    """F11（只在 Phase 12 的研究目錄）：預算探針 1×／2×／4× 對 TSTR 與 FD，基準與 DiT 各一條，w = 1 與 w_main 分開。

    這張圖是 F 系列裡唯一**跨執行目錄讀取**的：探針住在先導目錄（`runs/cifar10/`，1× 預算的家族），
    而它要比較的三種子 2× 結果住在研究目錄。把圖畫在研究目錄是因為 §4.10 規定先導的頁不重寫；
    讀的是先導那 12 格的 JSON，路徑寫在 caption 裡，先導目錄本身一個位元都不改。
    （另一個跨目錄讀取是先導的方向檢查：它讀倉庫根目錄的 MNIST 表。）

    工作目錄不是 `study = main` 的研究目錄、或找不到先導目錄，就回 None，這張圖跳過。
    """
    if run_marker().study != "main" or not PILOT_CELLS_FROM_STUDY.exists():
        return None
    evaluation = get_profile(False).evaluation
    w_values = [1.0, evaluation.w_main]
    models = [("ddpm_unet_pixel", "baseline U-Net", "#1f77b4"), ("ddpm_dit_pixel", "D: DiT", "#d62728")]
    multipliers = [1, 2, 4]

    def pilot_cell(base: str, multiplier: int, w: float) -> dict | None:
        name = base if multiplier == 1 else f"{base}_b{multiplier}"
        path = PILOT_CELLS_FROM_STUDY / f"{name}-ddim50-w{w}-s0.json"
        if not path.exists():
            return None
        cell = read_json(path)
        return cell if cell.get("valid") else None

    series = []
    for base, label, colour in models:
        for w in w_values:
            points = [(m, pilot_cell(base, m, w)) for m in multipliers]
            if any(cell is None for _, cell in points):
                continue
            series.append({
                "label": f"{label}, w={w:g}",  # PNG 裡只放 ASCII（§4.10 規則 2）
                "colour": colour,
                "style": "-" if w == 1.0 else "--",
                "points": [(m, dig(cell, "tstr.accuracy"), dig(cell, "features.fd")) for m, cell in points],
            })
    if not series:
        return None

    # 研究目錄的三種子（2×、從零訓練）疊上去：同一個預算下「接續」與「從頭」是否一致。
    study = {}
    for base, label, colour in models:
        for w in w_values:
            values = [
                (dig(c, "tstr.accuracy"), dig(c, "features.fd"))
                for c in valid_cells(cells)
                if c.get("model") == base and c.get("sampler") == "ddim" and c.get("steps") == 50 and c.get("w") == w
            ]
            if len(values) == 3:
                study[(base, w)] = (
                    [statistics.fmean(v[0] for v in values), statistics.stdev(v[0] for v in values)],
                    [statistics.fmean(v[1] for v in values), statistics.stdev(v[1] for v in values)],
                    colour,
                    w,
                )

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for index, (axis, title) in enumerate(zip(axes, ("TSTR", "FD (judge feature space)"))):
        for s in series:
            axis.plot([p[0] for p in s["points"]], [p[1 + index] for p in s["points"]],
                      color=s["colour"], linestyle=s["style"], marker="o", markersize=5, linewidth=1.2,
                      alpha=0.9, label=s["label"] if index == 0 else None)
        for (base, w), (tstr, fd, colour, _) in study.items():
            mean, std = (tstr, fd)[index]
            axis.errorbar([2], [mean], yerr=[std], color=colour, marker="D", markersize=7,
                          markerfacecolor="none", capsize=3, linestyle="none",
                          label=("study dir, 3 seeds (2x, from scratch)" if index == 0 and (base, w) == next(iter(study)) else None))
        axis.set_xscale("log", base=2)
        axis.set_xticks(multipliers)
        axis.set_xticklabels([f"{m}×" for m in multipliers])
        axis.set_xlabel("training budget (x 18,720 steps)", fontsize=9)
        axis.set_ylabel(title, fontsize=9)
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
    refs = reference_lines()
    if refs.get("ceiling"):
        axes[0].axhline(refs["ceiling"], color="#555", linestyle=":", linewidth=1, label="real ceiling (TSTR)")
    axes[0].legend(fontsize=6.5, loc="lower right")
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "budget_probe.png")
    return {
        "figure_id": "F11",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "series": [s["label"] for s in series],
        "caption": (
            "F11 預算探針：實線與虛線是**先導目錄** `runs/cifar10/results/cells/` 裡種子 0 的 12 格（基準與 DiT 在 1×／2×／4× 預算、"
            "DDIM-50、w = 1 與 w = 2），4× 的兩格是 Phase 12 任務 3(c) 補的；空心菱形是本研究目錄三個種子在 2× 從零訓練的平均與標準差。"
            "兩者在同一個預算下相符，支持「接續訓練等於一次跑完」這個前提。基準在 2× 之後幾乎不再進步，DiT 到 4× 仍在明顯改善，"
            "所以研究採用的 2× 預算下，軸向 D 有一部分量到的是收斂速度而不是骨幹的上限。先導的點只有一個種子。" + CAPTION_CAVEAT
        ),
    }


F_SERIES = [make_f1, make_f2, make_f3, make_f4, make_f5, make_f6, make_f7, make_f8, make_f9, make_f10, make_f11]


# --------------------------------------------------------------------------------------
# Phase 8：似然表、消融表、等效 w 表（plan.md §4.10）
# --------------------------------------------------------------------------------------


def load_json_dir(directory: Path) -> list[dict]:
    if not directory.exists():
        return []
    return [read_json(path) for path in sorted(directory.glob("*.json"))]


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def write_csv_table(path: Path, header: list[str], rows: list[list]) -> Path:
    """寫一份機器可讀的表：None 寫成空字串、無窮大寫成 `inf`，與 `all_cells.csv` 的約定相同，下游不必再特判。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if v is None else ("inf" if v == float("inf") else v) for v in row])
    return path


def likelihood_rows() -> list[dict]:
    """`results/phase8/vae_likelihood/*.json` 每份一列，歸檔的 `results/phase8/archive/vae_likelihood/*.json` 也列並標 `archived`；
    Phase 8 前半寫出的檔沒有分項與聚合後驗 KL，用 None。"""
    rows = []
    sources = [(data, False) for data in load_json_dir(VAE_LIKELIHOOD_DIR)]
    sources += [(data, True) for data in load_json_dir(ARCHIVE_LIKELIHOOD_DIR)]
    for data, archived in sources:
        rows.append({
            "model": data.get("model"), "train_seed": data.get("train_seed"), "k": data.get("k"), "archived": archived,
            "data": data.get("data") or ("binarise" if data.get("binarised") else "grey"),
            "likelihood": data.get("likelihood"),
            "elbo": data.get("elbo_true_label"), "reconstruction": data.get("reconstruction_true_label"),
            "kl": data.get("kl_true_label"), "iwae": data.get("iwae_true_label"),
            "iwae_class_marginal": data.get("iwae_class_marginal"), "nll_class_marginal": data.get("nll_class_marginal"),
            "aggregate_kl_mean": dig(data, "aggregate_posterior_kl.mean"),
            "aggregate_kl_pooled": dig(data, "aggregate_posterior_kl.pooled"),
            "seconds": data.get("seconds"), "n_images": data.get("n_images"),
        })
    return sorted(rows, key=lambda r: (str(r["model"]), r["train_seed"] or 0, r["k"] or 0))


def write_vae_likelihood_table(rows: list[dict]) -> Path:
    """`results/tables/vae_likelihood.md`（§4.10）：`likelihood_rows` 的每一列，歸檔的紀錄也列出並標「歸檔」。

    歸檔的列照樣出現，是因為「不刪除、只搬移」（plan.md §4.8）：搬走的紀錄仍然要查得到，只是要讓讀者分得出它不屬於任何矩陣。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    header = ["模型", "種子", "資料", "似然", "k", "ELBO", "重建", "KL", "IWAE", "IWAE 類別邊際", "NLL 類別邊際",
              "聚合後驗 KL（每類平均／合併）", "秒"]
    body = [[
        f"`{r['model']}`" + ("（歸檔）" if r.get("archived") else ""), str(r["train_seed"]), str(r["data"]), str(r["likelihood"]), str(r["k"]),
        num(r["elbo"], ".2f"), num(r["reconstruction"], ".2f"), num(r["kl"], ".2f"), num(r["iwae"], ".2f"),
        num(r["iwae_class_marginal"], ".2f"), num(r["nll_class_marginal"], ".2f"),
        f"{num(r['aggregate_kl_mean'], '.2f')} / {num(r['aggregate_kl_pooled'], '.2f')}", num(r["seconds"], ".0f"),
    ] for r in rows]
    lines = [
        "# VAE 的測試集似然（nats／張）",
        "",
        "以真實標籤為條件的 ELBO = 重建 − KL；IWAE 的類別邊際是 log Σ_y (1/10) p(x | y)，NLL 類別邊際是它的負值；",
        "聚合後驗 KL 是訓練集上每類以對角高斯近似的 q_agg(z | y) 對 N(0, I) 的 KL（每類平均／十類合併），",
        "它解釋「先驗取樣為什麼壞、事後密度取樣為什麼好」。**數字只在同一種資料表示法內可比**：Bernoulli 配動態二值化的",
        "NLL 可與文獻對照；continuous Bernoulli 在灰階資料上的值為正且沒有上界（plan.md §4.4）；去量化與扭曲各是另一個域。",
        *(["標「歸檔」的列來自 `results/phase8/archive/vae_likelihood/`：不屬於任何矩陣的舊變體，依「不刪除、只搬移」保留（plan.md §4.8）。"]
          if any(r.get("archived") for r in rows) else []),
        "",
        *(md_table(header, body) if body else ["（尚無似然紀錄。）"]),
    ]
    path = TABLES_DIR / "vae_likelihood.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


ABLATION_GROUP_ORDER = ["E-dz", "E-beta", "E-lik", "E-gate", "F-ema", "F-sn", "F-ndis", "F-cond", "F-orth", "F-r1", "C-cov"]
ABLATION_METRICS = [
    ("TSTR", "tstr.accuracy", ".4f"),
    ("TRTS", "trts.accuracy", ".4f"),
    ("FD", "features.fd", ".2f"),
    ("density", "features.prdc.density", ".3f"),
    ("coverage", "features.prdc.coverage", ".3f"),
    ("mem_rate", "memorization.mem_rate", ".4f"),
]


def ablation_group(model: str) -> str:
    """§6 的消融群組，由變體名判斷（變體名就是它改了什麼）。"""
    if model in E_LIK_VARIANTS:
        return "E-lik"
    if model == "cvae_bern_pixel" or model.endswith("_gmm30"):
        return "E-gate"
    if "_dz" in model:
        return "E-dz"
    if "_beta" in model:
        return "E-beta"
    if model.endswith("_noema"):
        return "F-ema"
    if model.endswith("_nosn") or model.endswith("_nosnns"):
        return "F-sn"
    if "_ndis" in model:
        return "F-ndis"
    if model.endswith("_concat"):
        return "F-cond"
    if model.endswith("_orth"):
        return "F-orth"
    if base_model(model) == "cgan_mlp2014_pixel":
        return "F-r1"
    if model == "ae_prior_latent_k1":
        return "C-cov"
    raise ValueError(f"{model!r} 不屬於 §6 的任何消融群組")


def overrides_text(model: str) -> str:
    variant = VARIANTS.get(model)
    if variant is None:
        return "—"
    return ", ".join(f"{key}={value}" for key, value in variant.overrides)


def ablation_records() -> tuple[dict[str, dict], list[dict]]:
    """回 (矩陣內格位的 {cell_id: JSON}, 矩陣外的紀錄)。

    矩陣外的紀錄不刪、只列出（§2.4 第 3 條與 2026-09-14 的決定）。Phase 9 任務 1 把它們從 `ablation/cells/` 搬到
    `results/phase8/archive/cells/`：舊主設定 `cvae_cb_pixel` 在 E-lik 格位以外的其餘格位，以及名字已經不在登錄表裡的
    舊變體（`cvae_cb_pixel_bern`）。兩個目錄都讀：`ablation/cells/` 裡若又出現矩陣外的 JSON，照樣列出而不是默默略過。
    """
    matrix_ids = {c.cell_id for c in build_ablation_matrix()}
    in_matrix: dict[str, dict] = {}
    extra: list[dict] = []
    sources = [(data, False) for data in load_json_dir(ABLATION_CELLS_DIR)]
    sources += [(data, True) for data in load_json_dir(ARCHIVE_CELLS_DIR)]
    for data, archived in sources:
        cell_id = data.get("cell_id")
        prefix = "歸檔：" if archived else ""
        try:
            parse_cell_id(cell_id)
        except (ValueError, TypeError):
            extra.append({"cell_id": cell_id, "reason": prefix + "舊模型名", "data": data})
            continue
        if cell_id in matrix_ids and not archived:
            in_matrix[cell_id] = data
            continue
        reason = prefix + ("與矩陣格位同 id" if cell_id in matrix_ids else "不在消融矩陣內")
        if is_continuous_bernoulli(parse_cell_id(cell_id).model):
            # 矩陣外的 CB 紀錄都產生於 2026-09-14-26 以前，影像是 λ 而不是解碼器均值
            reason += "（λ 成像）"
        extra.append({"cell_id": cell_id, "reason": reason, "data": data})
    return in_matrix, extra


def is_continuous_bernoulli(model: str) -> bool:
    """變體的似然是不是 continuous Bernoulli（登錄表的 overrides 決定）。"""
    variant = VARIANTS.get(model)
    return variant is not None and dict(variant.overrides).get("likelihood") == "cb"


def e_lik_rendering_rows(ablation: dict[str, dict]) -> list[list[str]]:
    """CB 列兩種成像的對照：`superseded_lambda/` 的 λ 成像紀錄對矩陣裡同一格的均值成像（同一個生成與擬合種子）。"""
    rows = []
    for old in load_json_dir(SUPERSEDED_LAMBDA_DIR):
        cell_id = old.get("cell_id")
        parsed = parse_cell_id(cell_id)
        new = ablation.get(cell_id)

        def pair(path_: str, spec: str) -> str:
            return f"{num(dig(old, path_), spec)} → {num(dig(new, path_), spec)}"

        rows.append([
            f"`{parsed.model}`", parsed.sampler, str(parsed.train_seed), pair("tstr.accuracy", ".4f"), pair("trts.accuracy", ".4f"),
            pair("features.fd", ".2f"), pair("features.prdc.density", ".3f"), pair("features.prdc.coverage", ".3f"),
        ])
    return rows


def _metric_cells(data: dict | None) -> list[str]:
    if data is None:
        return ["—"] * (1 + len(ABLATION_METRICS))
    return [str(data.get("valid")), *[num(dig(data, path_), spec) for _, path_, spec in ABLATION_METRICS]]


def _metric_values(data: dict | None) -> list:
    if data is None:
        return [None] * (1 + len(ABLATION_METRICS))
    return [data.get("valid"), *[dig(data, path_) for _, path_, spec in ABLATION_METRICS]]


def e_lik_rows(main_cells: list[dict], ablation: dict[str, dict]) -> list[list[str]]:
    """E-lik 的摘要列：主設定在前，五個變體在後；每列合併似然 JSON、訓練摘要與兩個格位。

    每格是有紀錄的種子（§6 的 0、1、2）的 mean ± std，只有一個種子時只印平均；「種子」欄是有 prior 格位的種子數，
    degenerate 欄是觸發保險絲的種子數。似然：變體只讀 k = 100 的檔，主設定讀協定的 k = 1000。
    """
    main_by_id = {c["cell_id"]: c for c in main_cells}
    rows = []
    for name in ("cvae_bern_pixel", *E_LIK_VARIANTS):
        is_main = name == "cvae_bern_pixel"
        cells_source = main_by_id if is_main else ablation
        summaries: list[dict] = []
        likelihoods: list[dict] = []
        priors: list[dict] = []
        gmms: list[dict] = []
        for seed in TRAIN_SEEDS:
            summary_path = (TRAIN_RESULTS_DIR if is_main else ABLATION_TRAIN_DIR) / f"{name}_s{seed}.json"
            if summary_path.exists():
                summaries.append(read_json(summary_path))
            # 變體只讀 k = 100 的檔：`cvae_cb_pixel` 的種子 1、2 另有它還是主設定時算的 k = 1000 檔，混進來會讓一列有兩種 k
            candidates = [VAE_LIKELIHOOD_DIR / (f"{name}_s{seed}.json" if is_main else f"{name}_s{seed}_k100.json")]
            likelihood = next((read_json(p) for p in candidates if p.exists()), None)
            if likelihood is not None:
                likelihoods.append(likelihood)
            for sampler, bucket in (("prior", priors), ("gmm", gmms)):
                cell = cells_source.get(f"{name}-{sampler}1-tau1.0-s{seed}")
                if cell is not None:
                    bucket.append(cell)
        variant = VARIANTS.get(name)
        first = summaries[0] if summaries else {}
        pair = f"{first.get('likelihood') or (dict(variant.overrides).get('likelihood') if variant else 'bernoulli')}／" \
               f"{first.get('data') or (dict(variant.overrides).get('data') if variant else 'binarise')}"
        fuses = [bool(s["degenerate_likelihood"]) for s in summaries if s.get("degenerate_likelihood") is not None]
        fuse_text = "—" if not fuses else (f"是（{sum(fuses)}／{len(fuses)}）" if any(fuses) else "否")

        def pm(records: list[dict], path_: str, spec: str) -> str:
            return format_pm(*mean_std([v for v in (dig(r, path_) for r in records) if v is not None]), spec)

        rows.append([
            f"`{name}`" + ("（主設定）" if is_main else ""), pair, str(len(priors)),
            pm(likelihoods, "elbo_true_label", ".2f"), pm(likelihoods, "reconstruction_true_label", ".2f"),
            pm(likelihoods, "kl_true_label", ".2f"), pm(likelihoods, "aggregate_posterior_kl.mean", ".2f"),
            pm(summaries, "logits_p99", ".1f"), pm(summaries, "reconstruction_log_prob_per_pixel", ".3f"),
            fuse_text,
            pm(priors, "tstr.accuracy", ".4f"), pm(priors, "features.fd", ".2f"), pm(priors, "features.prdc.coverage", ".3f"),
            pm(gmms, "tstr.accuracy", ".4f"), pm(gmms, "features.fd", ".2f"), pm(gmms, "features.prdc.coverage", ".3f"),
        ])
    return rows


def write_ablation_tables(main_cells: list[dict]) -> tuple[Path, Path]:
    """`results/tables/ablation.{md,csv}`：§6 的消融格位依群組列出，每組附基底模型同 (取樣器, 值, 種子) 的主矩陣格位作參考列。"""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    in_matrix, extra = ablation_records()
    main_by_id = {c["cell_id"]: c for c in main_cells}
    header = ["群組", "模型", "基底", "覆寫", "取樣器", "旋鈕", "值", "種子", "valid", *[m[0] for m in ABLATION_METRICS]]
    csv_header = ["group", "model", "base", "overrides", "sampler", "knob", "knob_value", "train_seed", "is_reference",
                  "cell_id", "valid", "tstr", "trts", "fd", "density", "coverage", "mem_rate"]
    md_rows: list[list[str]] = []
    csv_rows: list[list] = []
    cells_by_group: dict[str, list] = {}
    for cell in build_ablation_matrix():
        cells_by_group.setdefault(ablation_group(cell.model), []).append(cell)
    done_count = 0
    for group in ABLATION_GROUP_ORDER:
        references: list[str] = []
        for cell in cells_by_group.get(group, []):
            data = in_matrix.get(cell.cell_id)
            done_count += data is not None
            base = base_model(cell.model)
            md_rows.append([group, f"`{cell.model}`", f"`{base}`", overrides_text(cell.model), cell.sampler, cell.knob,
                            format_knob_value(cell.value), str(cell.train_seed), *_metric_cells(data)])
            csv_rows.append([group, cell.model, base, overrides_text(cell.model), cell.sampler, cell.knob, cell.value,
                             cell.train_seed, 0, cell.cell_id, *_metric_values(data)])
            if cell.model != base:
                base_id = make_cell_id(base, cell.sampler, 1, cell.value, cell.train_seed)
                if base_id in main_by_id and base_id not in references:
                    references.append(base_id)
        for base_id in references:
            data = main_by_id[base_id]
            parsed = parse_cell_id(base_id)
            md_rows.append([f"{group}（基底）", f"`{parsed.model}`", "", "—", parsed.sampler, parsed.knob,
                            format_knob_value(parsed.value), str(parsed.train_seed), *_metric_cells(data)])
            csv_rows.append([group, parsed.model, parsed.model, "", parsed.sampler, parsed.knob, parsed.value,
                             parsed.train_seed, 1, base_id, *_metric_values(data)])

    total = len(build_ablation_matrix())
    lines = [
        "# 消融格位（plan.md §6）",
        "",
        f"矩陣 {total} 格，已評估 {done_count} 格；每個變體只改基底的一個設定，寫在「覆寫」欄。「（基底）」列是基底模型在主矩陣裡",
        "同一個 (取樣器, 旋鈕值, 種子) 的格位，供對照。數字是單一種子（F-ema、E-lik 與 C-cov 的每個種子各列一行），不是平均。",
        "",
        "## E-lik：似然與資料表示法（三個種子）",
        "",
        "每列合併似然 JSON（`vae_likelihood/`，變體用 k = 100 的檔）、訓練摘要（保險絲）與 τ = 1 的 prior 與 gmm 兩格；",
        "每格是有紀錄的種子的 mean ± std（只有一個種子時只印平均），「種子」欄是有 prior 格位的種子數，degenerate 欄是觸發保險絲的種子數。",
        "「abs(ℓ) 99 百分位」是測試集後驗均值重建的 logits 絕對值的 99 百分位，「每像素重建」是它的每像素對數似然；",
        "連續似然超過 5 nats 或 200 就標 degenerate（plan.md §4.4）。CB 列的影像是解碼器均值 μ(λ)，下一節附 λ 成像的對照。",
        "",
        *md_table(["變體", "似然／資料", "種子", "ELBO", "重建", "KL", "聚合後驗 KL", "abs(ℓ) 99 百分位", "每像素重建", "degenerate",
                   "prior τ=1 TSTR", "FD", "coverage", "gmm TSTR", "FD", "coverage"], e_lik_rows(main_cells, in_matrix)),
        "",
    ]
    rendering_rows = e_lik_rendering_rows(in_matrix)
    if rendering_rows:
        lines += [
            "### CB 列的成像：λ（論文慣例）→ 解碼器均值 μ(λ)",
            "",
            "continuous Bernoulli 的均值不是 λ（Loaiza-Ganem & Cunningham 2019 Eq. 8；論文的圖展示的是 λ）。2026-09-14-26 以前",
            f"CB 三列存的是 λ，扭曲變體又對 λ 做 f_γ⁻¹，影像被夾成近乎二值；那 {len(rendering_rows)} 份紀錄搬到 `results/phase8/ablation/superseded_lambda/`，",
            "矩陣裡現在是均值成像。每格是「λ → μ(λ)」，生成種子與擬合種子相同，只換成像；「→ —」表示同 id 的均值成像格位還沒有紀錄。",
            "",
            *md_table(["變體", "取樣器", "種子", "TSTR", "TRTS", "FD", "density", "coverage"], rendering_rows),
            "",
        ]
    lines += [
        "## 全部消融格位",
        "",
        *md_table(header, md_rows),
    ]
    if extra:
        lines += [
            "",
            "## 矩陣之外的紀錄",
            "",
            "這些 JSON 不屬於 §6 的矩陣，Phase 9 任務 1 把它們搬到 `results/phase8/archive/cells/`（原因欄標「歸檔」）：2026-09-14",
            "從主矩陣搬來的舊主設定 `cvae_cb_pixel` 在 E-lik 格位以外的其餘格位（τ 掃描與 gauss）與舊變體名的格位。",
            "依「不刪除、只搬移」保留；不進任何表與圖的統計。CB 的這些紀錄都是 λ 成像（2026-09-14-26 以前），",
            "與矩陣裡均值成像的 CB 列不可直接比較；與 E-lik 格位同 id 的 λ 成像紀錄在 `superseded_lambda/`，見上面的成像對照。",
            "",
            *md_table(["cell_id", "原因", "valid", *[m[0] for m in ABLATION_METRICS]],
                      [[f"`{e['cell_id']}`", e["reason"], *_metric_cells(e["data"])] for e in extra]),
        ]
    md_path = TABLES_DIR / "ablation.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(TABLES_DIR / "ablation.csv", csv_header, csv_rows)
    return md_path, csv_path


def baseline_coverage_curve(cells: list[dict]) -> list[tuple[float, float]]:
    """基準 DDPM（ancestral1000）沿 w_grid 的種子平均 coverage，w 遞增。"""
    by_w: dict[float, list[dict]] = {}
    for c in valid_cells(cells):
        if (c["model"], c["sampler"], c["steps"]) == ("ddpm_unet_pixel", "ancestral", 1000):
            by_w.setdefault(c["w"], []).append(c)
    return [(w, seed_mean(by_w[w], "features.prdc.coverage")[0]) for w in sorted(by_w)]


def inverse_piecewise_linear(curve: list[tuple[float, float]], target: float) -> float | None:
    """在 (w, coverage) 的折線上找 coverage = target 的 w；沿 w 遞增掃描，取第一個跨越的線段；範圍外回 None。"""
    for (w0, y0), (w1, y1) in zip(curve, curve[1:]):
        low, high = min(y0, y1), max(y0, y1)
        if low <= target <= high:
            if y1 == y0:
                return w0
            return w0 + (target - y0) / (y1 - y0) * (w1 - w0)
    return None


EQUIVALENT_W_FAMILIES = [("E", "cvae_bern_pixel", "prior"), ("F", "cgan_sn_pixel", "direct")]


def baseline_tstr_points(cells: list[dict]) -> list[tuple[float, float, float | None]]:
    """基準 DDPM（ancestral1000）沿 w_grid 的 (w, 種子平均 TSTR, 種子標準誤)，w 遞增；只有一個種子時標準誤是 None。"""
    by_w: dict[float, list[float]] = {}
    for c in valid_cells(cells):
        if (c["model"], c["sampler"], c["steps"]) == ("ddpm_unet_pixel", "ancestral", 1000):
            value = dig(c, "tstr.accuracy")
            if value is not None:
                by_w.setdefault(c["w"], []).append(value)
    points = []
    for w in sorted(by_w):
        mean, std = mean_std(by_w[w])
        points.append((w, mean, std / len(by_w[w]) ** 0.5 if std is not None else None))
    return points


def interpolate_at_w(points: list[tuple[float, float, float | None]], w: float) -> tuple[float | None, float | None]:
    """在 (w, 值, 標準誤) 的折線上取 w 處的值（線性內插）與標準誤（線段兩端較大的那個）；範圍外回 (None, None)。"""
    for (w0, v0, s0), (w1, v1, s1) in zip(points, points[1:]):
        if w0 <= w <= w1:
            fraction = 0.0 if w1 == w0 else (w - w0) / (w1 - w0)
            return v0 + fraction * (v1 - v0), (None if s0 is None or s1 is None else max(s0, s1))
    return None, None


def equivalent_w_rows(cells: list[dict]) -> list[dict]:
    """每個 τ（E 的 prior）與每個 ψ（F）：三個種子的平均 coverage、基準曲線上取到同一個 coverage 的 w，
    以及在那個 w 上內插出的基準 TSTR 與家族 TSTR 的差——同一個 coverage 下的 TSTR 差（Q2；CHANGELOG 2026-09-14-27）。
    差的標準誤是家族的種子標準誤與基準在線段兩端較大的種子標準誤的平方和開根號。
    """
    curve = baseline_coverage_curve(cells)
    tstr_points = baseline_tstr_points(cells)
    good = valid_cells(cells)
    rows = []
    for family, model, sampler in EQUIVALENT_W_FAMILIES:
        by_value: dict[float, list[dict]] = {}
        for c in good:
            if c["model"] == model and c["sampler"] == sampler:
                by_value.setdefault(cell_knob(c)[1], []).append(c)
        for value in sorted(by_value):
            group = by_value[value]
            mean, std = seed_mean(group, "features.prdc.coverage")
            equivalent_w = inverse_piecewise_linear(curve, mean) if (curve and mean is not None) else None
            tstr_values = [v for v in (dig(c, "tstr.accuracy") for c in group) if v is not None]
            tstr_mean, tstr_std = mean_std(tstr_values)
            baseline_tstr, baseline_se = interpolate_at_w(tstr_points, equivalent_w) if equivalent_w is not None else (None, None)
            gap = tstr_mean - baseline_tstr if (tstr_mean is not None and baseline_tstr is not None) else None
            family_se = tstr_std / len(tstr_values) ** 0.5 if tstr_std is not None else None
            gap_se = (
                (family_se ** 2 + baseline_se ** 2) ** 0.5
                if (gap is not None and family_se is not None and baseline_se is not None) else None
            )
            rows.append({
                "family": family, "model": model, "knob": KNOB_BY_SAMPLER[sampler], "value": value,
                "coverage_mean": mean, "coverage_std": std, "n_seeds": len(group), "equivalent_w": equivalent_w,
                "tstr_mean": tstr_mean, "tstr_std": tstr_std, "baseline_tstr": baseline_tstr,
                "tstr_gap": gap, "tstr_gap_se": gap_se,
            })
    return rows


def write_equivalent_w_tables(cells: list[dict]) -> tuple[Path, Path]:
    """`results/tables/equivalent_w.{md,csv}`（§4.10）：E 的每個 τ、F 的每個 ψ 在基準 DDPM 的 coverage 曲線上對應的 w。

    三個旋鈕的值本身不可比，所以改用它們造成的 coverage 當共同的尺度；在同一個 coverage 下比 TSTR，
    才分得出「家族的類別忠實度比基準差」與「只是旋鈕把多樣性推到不同位置」。數字由 `equivalent_w_rows` 算。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    curve = baseline_coverage_curve(cells)
    rows = equivalent_w_rows(cells)
    header = ["家族", "模型", "旋鈕", "值", "coverage（種子平均）", "n", "等效 w", "TSTR（種子平均）", "基準在等效 w 的 TSTR", "TSTR 差（pp）"]

    def gap_text(r: dict) -> str:
        if r["tstr_gap"] is None:
            return "—"
        return f"{r['tstr_gap'] * 100:+.2f}" + (f" ± {r['tstr_gap_se'] * 100:.2f}" if r["tstr_gap_se"] is not None else "")

    body = [[
        r["family"], f"`{r['model']}`", r["knob"], format_knob_value(r["value"]),
        format_pm(r["coverage_mean"], r["coverage_std"], ".3f"), str(r["n_seeds"]),
        "—" if r["equivalent_w"] is None else f"{r['equivalent_w']:.2f}",
        format_pm(r["tstr_mean"], r["tstr_std"], ".4f"),
        "—" if r["baseline_tstr"] is None else f"{r['baseline_tstr']:.4f}",
        gap_text(r),
    ] for r in rows]
    curve_text = "、".join(f"w = {w:g}: {cov:.3f}" for w, cov in curve) if curve else "（尚無基準格位）"
    lines = [
        "# 等效 w（plan.md §4.10）",
        "",
        "對 E 的每個 τ 與 F 的每個 ψ，找基準 DDPM（`ddpm_unet_pixel`，ancestral1000）沿 w_grid 的種子平均 coverage 曲線上",
        "取到同一個 coverage 的 w（分段線性反插，沿 w 遞增取第一個跨越的線段；超出基準範圍記 `—`）。",
        "這是三個旋鈕之間唯一有意義的換算：不比旋鈕值，只比它們造成的 coverage。",
        "在等效 w 上用同一個線段內插基準的種子平均 TSTR，最後一欄是家族的 TSTR 減去它（同一個 coverage 下的 TSTR 差，百分點）；",
        "± 是家族的種子標準誤與基準在線段兩端較大的種子標準誤的平方和開根號。",
        "",
        f"基準曲線：{curve_text}。",
        "",
        *(md_table(header, body) if body else ["（尚無 E 或 F 的格位。）"]),
    ]
    md_path = TABLES_DIR / "equivalent_w.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "equivalent_w.csv",
        ["family", "model", "knob", "knob_value", "coverage_mean", "coverage_std", "n_seeds", "equivalent_w",
         "tstr_mean", "tstr_std", "baseline_tstr_at_equivalent_w", "tstr_gap", "tstr_gap_se"],
        [[r["family"], r["model"], r["knob"], r["value"], r["coverage_mean"], r["coverage_std"], r["n_seeds"], r["equivalent_w"],
          r["tstr_mean"], r["tstr_std"], r["baseline_tstr"], r["tstr_gap"], r["tstr_gap_se"]] for r in rows],
    )
    return md_path, csv_path


# --------------------------------------------------------------------------------------
# Phase 9：特徵空間的穩健性（§4.7 第 6 項、§4.10）
# --------------------------------------------------------------------------------------

# 判定句的刻度（Phase 9 的決定，記在 CHANGELOG）：τ-b = 1 是同序、≥ 0.6 是大致同序、大於 0 是部分同序、其餘是不同序；
# 同 coverage 的 TSTR 差超過 2 個標準誤才說高於或低於基準。
TAU_B_MOSTLY = 0.6
GAP_SE_MULTIPLE = 2.0
ROBUSTNESS_FAMILY_METRICS = [
    ("FD", "features.fd"),
    ("coverage", "features.prdc.coverage"),
    ("density", "features.prdc.density"),
    ("precision", "features.prdc.precision"),
]
C_LINK_ROWS = [row for row in UNSHARPENED_ROWS if row[1] == "ae_prior_latent"]
ROBUSTNESS_GAP_POINTS = [("F", "psi", float("inf")), ("F", "psi", 1.0), ("E", "tau", 1.0)]
BLUR_TABLE_SIGMAS = (0.0, 0.5, 1.0)


def kendall_tau_b(x: list, y: list) -> float | None:
    """Kendall τ-b（並列時的版本）；成對都有值的少於兩個、或任一邊全部並列時回 None。§2.1 不用 scipy，自己寫。"""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    if n < 2:
        return None
    concordant = discordant = tied_x = tied_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = pairs[i][0] - pairs[j][0]
            dy = pairs[i][1] - pairs[j][1]
            tied_x += dx == 0
            tied_y += dy == 0
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    total = n * (n - 1) / 2
    denominator = ((total - tied_x) * (total - tied_y)) ** 0.5
    return None if denominator == 0 else (concordant - discordant) / denominator


def order_verdict(tau: float | None) -> str:
    if tau is None:
        return "—"
    if tau >= 1.0 - 1e-12:
        return "同序"
    if tau >= TAU_B_MOSTLY:
        return "大致同序"
    if tau > 0:
        return "部分同序"
    return "不同序"


def gap_verdict(gap: float | None, se: float | None) -> str:
    if gap is None or se is None:
        return "—"
    if gap > GAP_SE_MULTIPLE * se:
        return "高於基準"
    if gap < -GAP_SE_MULTIPLE * se:
        return "低於基準"
    return "在 2 個標準誤內"


def load_robustness_records(space: str) -> dict[str, dict]:
    """一個特徵空間的重打分紀錄（`results/robustness/<space>/`），鍵是 cell_id，方便 `overlay_space` 蓋回格位上。"""
    return {data["cell_id"]: data for data in load_json_dir(ROBUSTNESS_DIR / space)}


def overlay_space(cells: list[dict], records: dict[str, dict]) -> list[dict]:
    """把一個空間的 FD、PRDC 與 TRTS 蓋在 cell JSON 上；沒有紀錄的格位不進來。

    TSTR、記憶化與效率欄與特徵空間無關，沿用 cell JSON。TRTS 只在分類器空間有值，其他空間是 None——
    不能沿用協定 judge 的 TRTS，那會把兩個空間的數字混在同一列。
    """
    out = []
    for cell in cells:
        record = records.get(cell["cell_id"])
        if record is not None:
            out.append({**cell, "features": record["features"], "trts": record.get("trts")})
    return out


def configuration_means(cells: list[dict], specs: list[tuple], path_: str, target_of) -> list[float | None]:
    """一組列（標籤, 模型, 取樣器, 步數）在各自旋鈕目標值上的種子平均；只算 `valid` 的格位，沒有格位的列是 None。"""
    means: list[float | None] = []
    for _, model, sampler, steps in specs:
        knob = KNOB_BY_SAMPLER[sampler]
        target = target_of(knob)
        values = [
            dig(c, path_) for c in cells
            if c.get("valid", True) and c["model"] == model and c["sampler"] == sampler and c["steps"] == steps
            and knob_of(c) == (knob, target) and dig(c, path_) is not None
        ]
        means.append(mean_std(values)[0] if values else None)
    return means


def robustness_claims(cells: list[dict]) -> dict[str, dict]:
    """五條主張在每個空間的數字（§4.10），第一個空間是協定 judge；τ-b 都是對協定 judge 的同一組數字。"""
    unsharp = unsharpened_knob_value
    claims: dict[str, dict] = {}
    for space in ROBUST_SPACES:
        records = load_robustness_records(space)
        overlaid = overlay_space(cells, records)
        gaps = {point: (None, None) for point in ROBUSTNESS_GAP_POINTS}
        for row in equivalent_w_rows(overlaid):
            point = (row["family"], row["knob"], row["value"])
            if point in gaps:
                gaps[point] = (row["tstr_gap"], row["tstr_gap_se"])
        reference_path = ROBUSTNESS_REFERENCE_DIR / f"{space}.json"
        claims[space] = {
            "n_records": len(records),
            "reference": read_json(reference_path) if reference_path.exists() else None,
            "axis_fd": {
                W_MAIN: configuration_means(overlaid, MAIN_CONFIGURATIONS, "features.fd", lambda knob: W_MAIN),
                unsharp("w"): configuration_means(overlaid, MAIN_CONFIGURATIONS, "features.fd", unsharp),
            },
            "family": {
                title: configuration_means(overlaid, UNSHARPENED_ROWS, path_, unsharp)
                for title, path_ in ROBUSTNESS_FAMILY_METRICS
            },
            "c_link_fd": configuration_means(overlaid, C_LINK_ROWS, "features.fd", unsharp),
            "gaps": gaps,
        }
    judge = claims[PROTOCOL_SPACE]
    for data in claims.values():
        data["tau_axis"] = {w: kendall_tau_b(judge["axis_fd"][w], data["axis_fd"][w]) for w in data["axis_fd"]}
        data["tau_family"] = {title: kendall_tau_b(judge["family"][title], data["family"][title]) for title in data["family"]}
        data["tau_c_link"] = kendall_tau_b(judge["c_link_fd"], data["c_link_fd"])
    return claims


def protocol_agreement_summary(cells: list[dict]) -> dict:
    """協定 judge 的重打分對 cell JSON 的最大偏差（§4.7 第 6 項），`cells` 含主矩陣與消融的格位。"""
    records = load_robustness_records(PROTOCOL_SPACE)
    worst = {"fd_relative": 0.0, "prdc_absolute": 0.0, "trts_absolute": 0.0}
    checked = failed = 0
    for cell in cells:
        record = records.get(cell.get("cell_id"))
        if record is None:
            continue
        result = agreement(record, cell)
        checked += 1
        failed += not result["passed"]
        for key in worst:
            worst[key] = max(worst[key], result[key])
    return {"checked": checked, "failed": failed, **worst}


def blur_series(reference: dict | None, metric: str) -> list[float | None]:
    rows = ((reference or {}).get("blur") or {}).get("rows") or []
    by_sigma = {row["sigma"]: row["prdc"][metric] for row in rows}
    return [by_sigma.get(sigma) for sigma in BLUR_TABLE_SIGMAS]


def direction_word(series: list[float | None]) -> str:
    """σ = 0 到 0.5 的方向。"""
    if len(series) < 2 or series[0] is None or series[1] is None:
        return "—"
    return "上升" if series[1] > series[0] else "下降" if series[1] < series[0] else "不變"


def extreme_label(values: list[float | None], rows: list[tuple], highest: bool) -> str:
    candidates = [(value, rows[index][0]) for index, value in enumerate(values) if value is not None]
    if not candidates:
        return "—"
    return (max if highest else min)(candidates)[1]


def write_robustness_tables(cells: list[dict]) -> tuple[Path, Path]:
    """`results/tables/robustness.{md,csv}`（§4.10）：各空間的參考列與五條主張的次序、τ-b 與判定句。"""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ablation_cells = list(ablation_records()[0].values())
    claims = robustness_claims(cells)
    summary = protocol_agreement_summary([*cells, *ablation_cells])
    spaces = list(claims)
    expected = len(build_matrix()) + len(build_ablation_matrix())
    unsharp_w = unsharpened_knob_value("w")
    judge = claims[PROTOCOL_SPACE]

    def values_text(values: list[float | None], spec: str) -> str:
        return "／".join("—" if value is None else format(value, spec) for value in values)

    def tau_text(tau: float | None) -> str:
        return "—" if tau is None else f"{tau:+.2f}"

    csv_rows: list[list] = []
    lines = [
        "# 特徵空間的穩健性（plan.md §4.7 第 6 項、§4.10）",
        "",
        "協定 judge 的 256 維空間仍是每張表的定義。這裡把兩個矩陣已存的生成集合在另外四個空間裡重打分：`judge_s1` 換種子、",
        "`judge_f64` 換特徵維度、`ae_s1` 是另一個種子的自編碼器後驗均值、`pixel_pca` 是訓練集像素的前 128 個主成分；問的是 v1.0 與",
        "Phase 8 讀出來的次序在空間換掉之後還在不在。TSTR 與特徵空間無關，沿用 cell JSON；TRTS 只有分類器空間有。",
        "FD 的數值只在同一個空間之內可比，各空間的尺度與地板不同（見參考列）；比的是次序，以 Kendall τ-b 對協定 judge 的同一組數字計。",
        f"判定句的刻度：τ-b = 1 是「同序」，≥ {TAU_B_MOSTLY:g} 是「大致同序」，大於 0 是「部分同序」，其餘是「不同序」；",
        f"同 coverage 的 TSTR 差超過 {GAP_SE_MULTIPLE:g} 個標準誤才說「高於」或「低於」基準。",
        "",
        f"紀錄數（每個空間應有 {expected} 份）：" + "、".join(f"`{space}` {claims[space]['n_records']}" for space in spaces) + "。",
        f"協定 judge 的重打分對 cell JSON：比對 {summary['checked']} 格，超出容差 {summary['failed']} 格；最大偏差 FD 相對"
        f" {summary['fd_relative']:.1e}（容差 {AGREEMENT_FD_RELATIVE:.0e}），PRDC 絕對 {summary['prdc_absolute']:.1e}、"
        f"TRTS 絕對 {summary['trts_absolute']:.1e}（容差 {AGREEMENT_ABSOLUTE:.0e}）。",
        "",
    ]

    # 參考列
    reference_body = []
    for space in spaces:
        reference = claims[space]["reference"] or {}
        rvr = reference.get("real_vs_real") or {}
        shift = reference.get("binarise_shift") or {}
        density = blur_series(reference, "density")
        precision = blur_series(reference, "precision")
        reference_body.append([
            f"`{space}`", SPACE_SPECS[space].kind, str(reference.get("feature_dim", "—")),
            num(rvr.get("fd"), ".4g"), num(dig(rvr, "prdc.density"), ".3f"), num(dig(rvr, "prdc.coverage"), ".3f"),
            values_text(density, ".3f"), values_text(precision, ".3f"),
            num(shift.get("fd"), ".4g"), num(dig(shift, "prdc.density"), ".3f"), num(reference.get("test_accuracy"), ".4f"),
        ])
        for key, value in (("real_vs_real_fd", rvr.get("fd")), ("real_vs_real_density", dig(rvr, "prdc.density")),
                           ("real_vs_real_coverage", dig(rvr, "prdc.coverage")), ("binarise_fd", shift.get("fd")),
                           ("binarise_density", dig(shift, "prdc.density")), ("test_accuracy", reference.get("test_accuracy"))):
            csv_rows.append(["reference", space, key, key, value, None, None])
    lines += [
        "## 各空間的參考列",
        "",
        "real-vs-real 是 1,000／類的真實訓練子集對真實測試集（與格位同為 10,000 對 10,000），模糊與二值化是測試集的兩半與整份（§4.7 第 6 項）。",
        "",
        *md_table(["空間", "種類", "維度", "real-vs-real FD", "density", "coverage", "模糊 σ = 0／0.5／1 的 density",
                   "precision", "二值化 FD", "二值化 density", "測試準確率"], reference_body),
        "",
    ]

    # 主張 1
    axis_labels = [row[0] for row in MAIN_CONFIGURATIONS]
    body = []
    for space in spaces:
        data = claims[space]
        cells_text = []
        for w in (W_MAIN, unsharp_w):
            tau = data["tau_axis"][w]
            cells_text += [values_text(data["axis_fd"][w], ".4g"), tau_text(tau), order_verdict(tau)]
            for label, value in zip(axis_labels, data["axis_fd"][w]):
                csv_rows.append(["axis_fd", space, f"{label}@w{w:g}", "fd", value, None, None])
            csv_rows.append(["axis_fd", space, f"w{w:g}", "kendall_tau_b", tau, None, order_verdict(tau)])
        body.append([f"`{space}`", *cells_text])
    lines += [
        "## 主張 1：五個擴散設定的 FD 次序",
        "",
        f"種子平均的 FD，依序是 {'／'.join(axis_labels)}。",
        "",
        *md_table(["空間", f"{knob_text('w', W_MAIN)} 的 FD", "τ-b", "判定", f"{knob_text('w', unsharp_w)} 的 FD", "τ-b", "判定"], body),
        "",
    ]

    # 主張 2
    body = []
    for space in spaces:
        data = claims[space]
        row = [f"`{space}`"]
        for title, _ in ROBUSTNESS_FAMILY_METRICS:
            tau = data["tau_family"][title]
            row += [tau_text(tau), order_verdict(tau)]
            for spec, value in zip(UNSHARPENED_ROWS, data["family"][title]):
                csv_rows.append(["family_order", space, spec[0], title, value, None, None])
            csv_rows.append(["family_order", space, title, "kendall_tau_b", tau, None, order_verdict(tau)])
        row += [
            extreme_label(data["family"]["density"], UNSHARPENED_ROWS, highest=True),
            extreme_label(data["family"]["density"], UNSHARPENED_ROWS, highest=False),
            extreme_label(data["family"]["precision"], UNSHARPENED_ROWS, highest=True),
        ]
        body.append(row)
    lines += [
        "## 主張 2：未銳利化點的家族次序",
        "",
        f"未銳利化操作點表的 {len(UNSHARPENED_ROWS)} 列（主表七列、F0 與 C-link 三個先驗，各在自己旋鈕的恆等值），每個指標的種子平均排序對協定 judge 的 τ-b；",
        "最後三欄是 density 最高、最低與 precision 最高的列。各列的數字在 `robustness.csv`。",
        "",
        *md_table(["空間", "FD τ-b", "判定", "coverage τ-b", "判定", "density τ-b", "判定", "precision τ-b", "判定",
                   "density 最高", "density 最低", "precision 最高"], body),
        "",
    ]

    # 主張 3
    judge_direction = direction_word(blur_series(judge["reference"], "density"))
    body = []
    for space in spaces:
        reference = claims[space]["reference"]
        density = blur_series(reference, "density")
        precision = blur_series(reference, "precision")
        recall = blur_series(reference, "recall")
        direction = direction_word(density)
        same = "—" if "—" in (direction, judge_direction) else ("與 judge 同向" if direction == judge_direction else "與 judge 反向")
        body.append([f"`{space}`", values_text(density, ".3f"), values_text(precision, ".3f"), values_text(recall, ".3f"),
                     f"density {direction}，precision {direction_word(precision)}", same])
        for metric, series in (("density", density), ("precision", precision), ("recall", recall)):
            for sigma, value in zip(BLUR_TABLE_SIGMAS, series):
                csv_rows.append(["blur", space, f"sigma{sigma:g}", metric, value, None, None])
        csv_rows.append(["blur", space, "sigma0to0.5", "density_direction", None, None, same])
    lines += [
        "## 主張 3：density 與 precision 對模糊的反應",
        "",
        "測試集的一半原樣當參考、另一半做 σ 像素的高斯模糊（`blur_shift.json` 的切法），σ = 0、0.5、1 的 PRDC；方向指 σ = 0 到 0.5。",
        "",
        *md_table(["空間", "density", "precision", "recall", "方向", "判定"], body),
        "",
    ]

    # 主張 4
    c_link_labels = [row[0] for row in C_LINK_ROWS]
    body = []
    for space in spaces:
        data = claims[space]
        tau = data["tau_c_link"]
        body.append([f"`{space}`", values_text(data["c_link_fd"], ".4g"), tau_text(tau), order_verdict(tau)])
        for label, value in zip(c_link_labels, data["c_link_fd"]):
            csv_rows.append(["c_link_fd", space, label, "fd", value, None, None])
        csv_rows.append(["c_link_fd", space, "C-link", "kendall_tau_b", tau, None, order_verdict(tau)])
    lines += [
        "## 主張 4：C-link 三個先驗的 FD 次序",
        "",
        f"種子平均的 FD，依序是 {'／'.join(c_link_labels)}。",
        "",
        *md_table(["空間", "FD", "τ-b", "判定"], body),
        "",
    ]

    # 主張 5
    point_labels = [f"{family} {knob_text(knob, value)}" for family, knob, value in ROBUSTNESS_GAP_POINTS]
    body = []
    for space in spaces:
        data = claims[space]
        row = [f"`{space}`"]
        agree = 0
        for point, label in zip(ROBUSTNESS_GAP_POINTS, point_labels):
            gap, se = data["gaps"][point]
            verdict = gap_verdict(gap, se)
            agree += verdict != "—" and verdict == gap_verdict(*judge["gaps"][point])
            row.append("—" if gap is None else f"{gap * 100:+.2f}" + ("" if se is None else f" ± {se * 100:.2f}") + f"（{verdict}）")
            csv_rows.append(["matched_coverage_tstr_gap", space, label, "tstr_gap", gap, se, verdict])
        row.append(f"{agree}／{len(ROBUSTNESS_GAP_POINTS)}")
        body.append(row)
    lines += [
        "## 主張 5：同 coverage 的 TSTR 差（百分點）",
        "",
        "等效 w 表的算法搬到每個空間：基準 DDPM 的 coverage 曲線、家族的 coverage 都在該空間裡量，TSTR 不變；± 是標準誤。",
        "最後一欄是判定與協定 judge 相同的點數。",
        "",
        *md_table(["空間", *point_labels, "與 judge 同判定"], body),
    ]

    md_path = TABLES_DIR / "robustness.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(TABLES_DIR / "robustness.csv", ["claim", "space", "item", "metric", "value", "se", "verdict"], csv_rows)
    return md_path, csv_path


def robustness_section() -> list[str]:
    """檢視頁的 Phase 9 穩健性表（§4.10）。"""
    out = ["<h2>特徵空間的穩健性（Phase 9）</h2>"]
    path = TABLES_DIR / "robustness.md"
    if not path.exists():
        out.append('<p class="empty">尚未產生 <code>robustness.md</code>。</p>')
        return out
    return out + md_to_html_fragment(path.read_text(encoding="utf-8"))


def md_inline_to_html(text: str) -> str:
    """先 escape，再把成對的 `**` 換成 <strong>、成對的反引號換成 <code>；落單的原樣保留。"""
    escaped = esc_caption(text)  # escape 加粗體
    parts = escaped.split("`")
    if len(parts) % 2 == 0:
        return escaped
    return "".join(p if i % 2 == 0 else f"<code>{p}</code>" for i, p in enumerate(parts))


def md_to_html_fragment(text: str) -> list[str]:
    """把表格用的 markdown（標題、段落、`|` 表格、`**粗體**`、`` `code` ``）轉成檢視頁的 HTML 片段。"""
    out: list[str] = []
    table: list[str] = []

    def flush_table() -> None:
        if not table:
            return
        rows = [line.strip().strip("|").split("|") for line in table]
        body = [r for i, r in enumerate(rows) if i != 1]  # 第二列是 |---| 分隔線
        html_rows = []
        for index, row in enumerate(body):
            tag = "th" if index == 0 else "td"
            html_rows.append("<tr>" + "".join(f"<{tag}>{md_inline_to_html(c.strip())}</{tag}>" for c in row) + "</tr>")
        out.append("<table>" + "".join(html_rows) + "</table>")
        table.clear()

    for line in text.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if line.startswith("# "):
            out.append(f"<h3>{esc(line[2:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h4>{esc(line[3:])}</h4>")
        elif line.strip():
            out.append(f"<p>{md_inline_to_html(line)}</p>")
    flush_table()
    return out


def per_class_prdc_rows(cells: list[dict], metric: str, w_main: float, evaluation=None) -> list[list[str]]:
    """主表各列在主旋鈕值上的逐類 PRDC（種子平均），每類一欄；沒有格位的列全是 `—`。"""
    rows = []
    for label, model, sampler, steps in MAIN_TABLE_ROWS:
        knob = KNOB_BY_SAMPLER[sampler]
        target = w_main if knob == "w" else main_knob_value(knob, evaluation)
        group = [
            c for c in valid_cells(cells)
            if c["model"] == model and c["sampler"] == sampler and c["steps"] == steps and knob_of(c) == (knob, target)
            and dig(c, f"features.prdc.per_class.{metric}") is not None
        ]
        if not group:
            rows.append([label, *(["—"] * 10)])
            continue
        values = [mean_std([c["features"]["prdc"]["per_class"][metric][k] for c in group])[0] for k in range(10)]
        rows.append([f"{label} (n={len(group)})", *[f"{v:.3f}" for v in values]])
    return rows


def per_class_prdc_section(cells: list[dict], w_main: float, evaluation=None) -> list[str]:
    """檢視頁的逐類 PRDC 表（§4.10：以表呈現，不畫圖）：主表各列在主旋鈕值的種子平均 coverage 與 density，每類一欄。"""
    out = ["<h2>逐類的 PRDC（主表各列，主旋鈕值，種子平均）</h2>",
           "<p>coverage 低的類別就是生成器漏掉的那一類（mode dropping 的偵測器，§4.7 第 3 項）；density 高於 1 代表樣本擠在真實流形的密集區。"
           "逐類的 k = 5 鄰域在真實測試集的同一類裡取。</p>"]
    header = ["設定", *[str(k) for k in range(10)]]
    for metric, title in (("coverage", "coverage"), ("density", "density")):
        out.append(f"<h3>{title}</h3>")
        rows = per_class_prdc_rows(cells, metric, w_main, evaluation)
        html_rows = ["<tr>" + "".join(f"<th>{esc(h)}</th>" for h in header) + "</tr>"]
        html_rows += ["<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows]
        out.append("<table>" + "".join(html_rows) + "</table>")
    return out


def phase8_tables_section() -> list[str]:
    """檢視頁的 Phase 8 表格：等效 w、消融、VAE 似然（§4.10）。"""
    out = ["<h2>Phase 8 的表格</h2>"]
    for name in ("equivalent_w.md", "ablation.md", "vae_likelihood.md"):
        path = TABLES_DIR / name
        if not path.exists():
            out.append(f'<p class="empty">尚未產生 <code>{esc(name)}</code>。</p>')
            continue
        out += md_to_html_fragment(path.read_text(encoding="utf-8"))
    return out


def build_f_series(cells: list[dict]) -> list[dict]:
    """畫出所有輸入齊備的 F 圖，回傳它們的紀錄。"""
    records = []
    for producer in F_SERIES:
        record = producer(cells)
        if record is not None:
            records.append(record)
    return records



def merge_f_series_into_log(records: list[dict]) -> None:
    """把 F 圖的紀錄併進 `figures_log.json`，不動 V 系列的條目。

    兩支腳本共用同一份 log：`figures.py` 寫 V、這裡寫 F。逐 id 更新而不是整份覆寫，
    否則跑一次 `aggregate.py` 就會把 V 系列的紀錄清掉，而 index 上的圖會全部消失。
    """
    path = log_path()
    log = read_json(path) if path.exists() else {}
    log.setdefault("figures", {})
    for record in records:
        log["figures"][record["figure_id"]] = [record]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        __import__("json").dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

def load_figure_log() -> dict:
    """讀 `figures_log.json` 的 `figures`，回傳 {圖 id: 紀錄清單}；檔案不存在時回空字典，頁面照樣產生。"""
    path = log_path()
    if not path.exists():
        return {}
    figures = read_json(path).get("figures", {})
    # 每個 id 對應一份清單。舊的 log 每個 id 只存一筆紀錄（V2／V12 出現之前的形狀），
    # 在這裡就地正規化——一份沒重跑過的舊 log 不該讓整頁生不出來，
    # 而那正是這頁唯一的用途：先看看目前有什麼。
    return {
        fid: (records if isinstance(records, list) else [records])
        for fid, records in figures.items()
    }


def figure_section(log: dict) -> list[str]:
    """V 系列，依每筆紀錄自己帶的軸向分組。只列出實際存在的檔案。"""
    out = ["<h2>V 系列：影像圖</h2>"]
    # log 的每個 id 對應一份清單（V2 每格一張、V12 每個主格位一張）。
    # F 系列與 V 系列共用同一份 log，這裡必須把 F 排掉——否則它們會在自己那一節
    # 之外再出現一次，而 F 圖沒有 axis，會全部落進「跨軸向共用」那一組。
    everything = [
        r
        for fid in log
        if fid not in F_SERIES_IDS
        for r in log[fid]
        if (FIGURES_DIR / r["file"]).exists()
    ]
    # 這個目錄的矩陣裡沒有的軸向不出小節：CIFAR-10 不建 F0（plan.md §6），印「尚未產生」會讓人以為之後會有。
    # 矩陣裡有、只是還沒畫的軸向照舊標「尚未產生」。
    axes_in_matrix = {cell.axis for cell in build_matrix()} | {"shared"}
    for axis, title in axis_groups():
        records = [r for r in everything if r.get("axis", "shared") == axis]
        if not records and axis not in axes_in_matrix:
            continue
        out.append(f"<h3>{esc(title)}</h3>")
        if not records:
            out.append('<p class="empty">尚未產生。</p>')
            continue
        for record in records:
            fid = record.get("figure_id", "?")
            # log 裡的 file 本來就是相對於 figures/ 的路徑，而 index.html 也在 figures/ 裡，
            # 所以直接拿來當連結（V12 的 memorization/ 與 V2 的 cells/ 會有下一層）。
            src = record["file"]
            out.append(
                "<figure>"
                f'<img src="{esc(src)}" alt="{esc(fid)}">'
                f"<figcaption><strong>{esc(fid)}</strong>　{esc_caption(record.get('caption', ''))}"
                f"<br><small>取樣器 {esc(record.get('sampler', '—'))}．"
                f"種子鍵 <code>{esc(record.get('seed_key', '—'))}</code>．"
                f"{record.get('seconds', 0):.1f} 秒</small></figcaption>"
                "</figure>"
            )
    return out



def f_series_section(log: dict) -> list[str]:
    """F 系列：跨設定的比較圖，不分軸向。"""
    out = ["<h2>F 系列：從 JSON 畫的圖</h2>"]
    records = [r for fid in F_SERIES_IDS for r in log.get(fid, [])
               if (FIGURES_DIR / r["file"]).exists()]
    if not records:
        out.append('<p class="empty">尚未產生。</p>')
        return out
    for record in records:
        out.append(
            "<figure>"
            f'<img src="{esc(record["file"])}" alt="{esc(record.get("figure_id", ""))}">'
            f"<figcaption><strong>{esc(record.get('figure_id', ''))}</strong>　"
            f"{esc_caption(record.get('caption', ''))}</figcaption></figure>"
        )
    return out

def main_table_section() -> list[str]:
    """檢視頁的主表（§4.10：頁首之後的第一節），直接呈現 `results/tables/main_table.md`，與 README 的主表同一份。"""
    out = ["<h2>主表</h2>"]
    path = TABLES_DIR / "main_table.md"
    if not path.exists():
        out.append('<p class="empty">尚未產生 <code>main_table.md</code>。</p>')
        return out
    return out + md_to_html_fragment(path.read_text(encoding="utf-8"))


def cell_section(pilot: bool = False) -> list[str]:
    """格位瀏覽器（§4.10）：`results/cells/` 裡每一格一列，外加無效格位的清單。

    每列是主表的六個指標與有效性，連到它的 V2 縮圖；主旋鈕值、種子 0 的格位另連 V11（該模型的失敗圖廊）與
    V12（最近鄰配對）。只連實際存在的檔案：這頁沒有伺服器，壞連結不會 404，只會安靜地變成空白。
    無效的格位保留它的 JSON，但被排除在每張表與圖之外（§4.8），所以要在這裡單獨列出。
    `pilot`：CIFAR-10 先導的頁只有 V2（plan.md §4.10），說明與連結跟著少掉 V11、V12。
    """
    paths = sorted(CELLS_DIR.glob("*.json")) if CELLS_DIR.exists() else []
    out = ["<h2>格位</h2>"]
    if not paths:
        out.append(
            '<p class="empty">尚無格位結果。跑過 <code>scripts/run_matrix.py --run</code> 之後，'
            f"這裡會列出 §6 的 {len(build_matrix())} 格，含有效性與各自的 V2 縮圖連結。</p>"
        )
        return out
    cells = [read_json(path) for path in paths]
    invalid = [cell for cell in cells if not cell.get("valid", True)]
    out.append(
        f"<p>共 {len(cells)} 格，其中有效 {len(cells) - len(invalid)} 格。V2 是每格十類各六張的縮圖；"
        + ("這個目錄只畫 V2。</p>" if pilot else "V11 是 judge 讀錯的影像、V12 是離訓練集最近的配對，只有主旋鈕值、種子 0 的格位有。</p>")
    )

    out.append("<h3>無效的格位</h3>")
    if invalid:
        rows = ["<table><tr><th>cell_id</th><th>非有限值個數</th><th>最大絕對值</th></tr>"]
        for cell in invalid:
            rows.append(
                f"<tr><td><code>{esc(cell.get('cell_id'))}</code></td>"
                f"<td>{esc(dig(cell, 'generation.nonfinite_count'))}</td>"
                f"<td>{num(dig(cell, 'generation.max_abs'), '.3g')}</td></tr>"
            )
        out.append("".join(rows) + "</table>")
    else:
        out.append("<p>沒有無效的格位：每一格的 <code>generation.nonfinite_count</code> 都是 0。</p>")

    out.append("<h3>全部格位</h3>")
    header = ["cell_id", "軸向", "旋鈕", "種子", "valid", *[title for title, _, _ in MAIN_COLUMNS], "圖"]
    rows = ["<table><tr>" + "".join(f"<th>{esc(title)}</th>" for title in header) + "</tr>"]
    for cell in cells:
        cell_id = cell.get("cell_id", "")
        knob, value = knob_of(cell)
        is_main = not pilot and cell.get("train_seed") == 0 and value == main_knob_value(knob)
        links = []
        for label, relative in (
            ("V2", f"cells/{cell_id}.png"),
            ("V11", f"failure_gallery_{cell.get('model')}.png" if is_main else None),
            ("V12", f"memorization/{cell_id}.png" if is_main else None),
        ):
            if relative is not None and (FIGURES_DIR / relative).exists():
                links.append(f'<a href="{esc(relative)}">{label}</a>')
        rows.append(
            "<tr>"
            f"<td><code>{esc(cell_id)}</code></td><td>{esc(cell.get('axis'))}</td>"
            f"<td>{esc(knob_text(knob, value))}</td><td>{esc(cell.get('train_seed'))}</td>"
            f"<td>{'是' if cell.get('valid', True) else '否'}</td>"
            + "".join(f"<td>{num(dig(cell, path_), spec)}</td>" for _, path_, spec in MAIN_COLUMNS)
            + f"<td>{' '.join(links) if links else '—'}</td></tr>"
        )
    out.append("".join(rows) + "</table>")
    return out


def training_section(directories: tuple[Path, ...] | None = None) -> list[str]:
    """訓練摘要：`results/train/` 裡的每一份 JSON 一列。先導的頁另外讀 E 的變體摘要所在的目錄（`registry.train_summary_path`）。"""
    directories = directories if directories is not None else (TRAIN_RESULTS_DIR,)
    runs = [path for directory in directories if directory.exists() for path in sorted(directory.glob("*.json"))]
    out = ["<h2>訓練</h2>"]
    if not runs:
        out.append('<p class="empty">尚無訓練摘要。</p>')
        return out

    rows = [
        "<table><tr><th>模型</th><th>種子</th><th>步數</th><th>最終損失</th>"
        "<th>最後一個 epoch 均值</th><th>秒數</th><th>峰值顯存 (GiB)</th>"
        "<th>損失曲線點數</th><th>快照 epoch</th></tr>"
    ]
    for path in runs:
        data = read_json(path)
        peak = data.get("peak_vram_bytes")
        peak_cell = num(peak / 2**30 if peak else None, ".2f")
        rows.append(
            "<tr>"
            f"<td>{esc(data.get('model') or path.stem)}</td>"
            f"<td>{esc(data.get('train_seed'))}</td>"
            f"<td>{esc(data.get('steps'))}</td>"
            f"<td>{num(data.get('final_loss'), '.5f')}</td>"
            f"<td>{num(data.get('last_epoch_mean_loss'), '.5f')}</td>"
            f"<td>{num(data.get('total_seconds'), '.0f')}</td>"
            f"<td>{peak_cell}</td>"
            f"<td>{len(data.get('loss_curve') or [])}</td>"
            f"<td>{esc(data.get('snapshot_epochs') or '—')}</td></tr>"
        )
    rows.append("</table>")
    out.extend(rows)
    return out


def reference_section() -> list[str]:
    """參考數值。每一段都對應一份 `results/reference/` 下的 JSON，缺了就說缺了。

    每一段的有無都由檔案是否存在決定，不寫「某某屬於哪個 phase」這類字句：
    那種字句在檔案產生之後仍然留在頁上，讀者會被它誤導以為數字還沒有。
    """
    out = ["<h2>參考數值</h2>"]
    judge = REFERENCE_DIR / "judge.json"
    params = REFERENCE_DIR / "unet_params.json"
    ceiling = REFERENCE_DIR / "real_ceiling.json"
    sanity = REFERENCE_DIR / "metric_sanity.json"
    floors = REFERENCE_DIR / "loss_floors.json"

    if judge.exists():
        data = read_json(judge)
        out.append(
            f"<p>judge 測試準確率 <strong>{num(data.get('test_accuracy'))}</strong>"
            f"（門檻 {data.get('min_test_accuracy', 0.99)}）。"
            "TSTR 的每一格都用同一份配方另訓一個分類器，所以這個數字是所有分類指標的上界參考。</p>"
        )
    if params.exists():
        data = read_json(params)
        out.append(
            f"<p>基準 U-Net {data.get('params', 0):,} 參數、"
            f"每次前向 {num(data.get('gflops_forward'), '.3f')} GFLOPs。</p>"
        )
    if ceiling.exists():
        data = read_json(ceiling)
        rvr = data.get("real_vs_real") or {}
        out.append(
            f"<p>真實天花板 <strong>{num(data.get('accuracy_mean'))} ± "
            f"{num(data.get('accuracy_std'))}</strong>（同一套 TSTR 配方跑在真實訓練子集上，三個索引）。"
            f"這個 std 只含子集與分類器種子的變異、不含訓練種子，是格位間雜訊的<strong>下界</strong>。"
            f"real-vs-real：{rvr.get('n_per_side', '—')} 對真實測試集的 FD "
            f"<strong>{num(rvr.get('fd'), '.2f')}</strong>，即與格位同規模的有限樣本地板。</p>"
        )
    if sanity.exists():
        data = read_json(sanity)
        out.append(
            f"<p>metric sanity：測試集兩半的 FD {num(data.get('fd_real_vs_real_halves'), '.2f')}（應該小）、"
            f"雜訊對真實 {num(data.get('fd_noise_vs_real'), '.1f')}（應該大）、"
            f"τ_mem {num(data.get('tau'))}、null rate {num(data.get('null_rate'), '.4f')}（應接近 0.01）。"
            f"<code>fd_floor</code> 量的是 FD 的有限樣本偏差如何隨 n 下降。</p>"
        )
    if floors.exists():
        data = read_json(floors)
        latent = data.get("eps_latent") or {}
        out.append(
            "<p>訓練目標的內容盲地板（F6 的四條虛線）："
            f"ε／像素 <strong>{num(dig(data, 'eps_pixel.floor'))}</strong>、"
            f"ε／潛空間 <strong>{num(latent.get('floor'))}</strong>、"
            f"velocity／像素 <strong>{num(dig(data, 'velocity_pixel.floor'))}</strong>。"
            "定義是只知道每個座標的邊際均值與變異數、且對 x_t 線性的最佳預測子，"
            "其 MSE 對座標與 t 取平均（英文原文記在 JSON 的 <code>definition</code> 欄）。"
            f"像素空間有 {num(dig(data, 'eps_pixel.constant_fraction'), '.1%')} 的座標在訓練集上是常數，"
            f"那裡的 ε 可由 x_t 精確反解，這是像素 ε 地板遠低於 mean(ᾱ) "
            f"{num(data.get('mean_alpha_bar'))} 的原因。</p>"
        )
    if not any(path.exists() for path in (judge, params, ceiling, sanity, floors)):
        out.append('<p class="empty">尚未產生（<code>scripts/reference.py --all</code>）。</p>')
    return out


def progress_paragraph() -> str:
    """MNIST 檢視頁的「目前進度」一段，由 `results/` 推導：已訓練的網路、已評估的格位數與還沒有格位的軸向。

    只列出 `results/` 裡實際存在的東西，所以這段文字不會隨專案進度過期；
    寫死的進度描述會被同一頁上的表格與格位否定，讀者卻分不出哪一邊是對的。
    CIFAR-10 的目錄用 `pilot_progress_paragraph`，它的分母是該目錄自己的矩陣。
    """
    networks = []
    autoencoder = False
    for path in sorted(TRAIN_RESULTS_DIR.glob("*.json")) if TRAIN_RESULTS_DIR.exists() else []:
        data = read_json(path)
        if data.get("model"):
            networks.append(f"{data['model']}_s{data.get('train_seed')}")
        elif data.get("kind") == "autoencoder" or path.stem.startswith("ae_"):
            autoencoder = True

    cells = [read_json(path) for path in sorted(CELLS_DIR.glob("*.json"))] if CELLS_DIR.exists() else []
    valid = sum(1 for cell in cells if cell.get("valid"))
    covered = {cell.get("axis") for cell in cells}
    pending = [title for axis, title in axis_groups() if axis not in covered and axis != "shared"]

    parts = ["<p><strong>目前進度：</strong>"]
    if networks:
        parts.append("已訓練 " + "、".join(f"<code>{esc(n)}</code>" for n in networks))
        parts.append("（外加自編碼器 <code>ae_s0</code>）" if autoencoder else "")
        parts.append("。")
    else:
        parts.append("尚無已訓練的網路。")
    parts.append(
        f"已評估 <strong>{len(cells)}/{len(build_matrix())}</strong> 個格位"
        f"（有效 {valid}）。"
    )
    if pending:
        parts.append("尚未開始：" + "、".join(esc(t) for t in pending) + "。")
    parts.append("</p>")
    return "".join(parts)


def build_index(evaluation=None) -> str:
    """MNIST 根目錄的檢視頁 `figures/index.html`（plan.md §4.10）。

    主表放在頁首之後的第一節，因為它是讀者最先要看的結論；其後依序是訓練摘要、F 系列、V 系列、格位瀏覽器、
    Phase 8 到 10 的表、參考數值與逐類 PRDC。每一節只呈現 `results/` 與 `figures_log.json` 裡已有的東西。
    CIFAR-10 的目錄不走這裡，而是 `build_pilot_index` 或 `build_study_index`。
    """
    evaluation =evaluation if evaluation is not None else get_profile(False).evaluation
    log = load_figure_log()
    parts = [
        "<!doctype html>",
        '<html lang="zh-Hant"><head><meta charset="utf-8">',
        # 沒有這一行，手機瀏覽器會假設頁面是桌面寬度（通常 980 px）再整頁縮小，
        # 於是圖與表全部小到看不清楚。這是「在手機上看不了」最主要的原因。
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>genlab 結果檢視</title>",
        f"<style>{STYLE}</style></head><body>",
        "<h1>genlab：MNIST 上的生成模型實作</h1>",
        f'<p class="meta">commit <code>{esc(git_commit())}</code>．'
        f"產生於 {esc(utc_timestamp())}．"
        "本頁由 <code>scripts/aggregate.py</code> 從 <code>results/</code> 產生，請勿手動編輯。</p>",
        "<p>這是本地檢視頁（plan.md §4.10 的檢視頁）：只用相對路徑、不連任何外部資源。"
        "圖上的中文說明都在這裡，PNG 內只有 ASCII 標籤——matplotlib 的預設字型沒有中文字符，"
        "燒進圖裡會讓它在別台機器上變成空框。</p>",
        progress_paragraph(),
    ]
    parts += main_table_section()
    parts += training_section()
    parts += f_series_section(log)
    parts += figure_section(log)
    parts += cell_section()
    parts += phase8_tables_section()
    parts += robustness_section()
    parts += train_cost_section()
    parts += reference_section()
    parts += per_class_prdc_section(load_cells(), evaluation.w_main, evaluation)
    parts.append("</body></html>")
    return "\n".join(parts)


def write_portable_index(page: str) -> Path:
    """把整頁連同所有 PNG 打包成**一個**檔案，供轉移到別的裝置觀看。

    `index.html` 用相對路徑指向五十幾個 PNG（§4.10），在本機沒問題，但那表示
    「把結果拿給別人看」等於要搬一整個目錄。這一版把每個 `src` 換成 base64 的
    data URI，於是整份成果變成一個可以用郵件、隨身碟或任何傳檔方式帶走的檔案，
    在手機上離線也能開。

    仍然**沒有任何外部資源**（§4.10）：data URI 是內嵌的，不是連出去的。
    也仍然沒有 JavaScript。體積約是 PNG 總和的 4/3（base64 的固定膨脹）。

    這個檔案不進版控（`.gitignore`）：它每次都能從 `figures/` 重新產生，
    而且每跑一次就變一次，追蹤它等於每個 commit 塞進一份幾 MB 的重複資料。
    """
    def inline(match: re.Match) -> str:
        relative = match.group(1)
        if relative.startswith("data:"):
            return match.group(0)
        path = FIGURES_DIR / relative
        if not path.exists():
            return match.group(0)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{encoded}"'

    portable = re.sub(r'src="([^"]+)"', inline, page)
    portable = portable.replace(
        "<title>genlab 結果檢視</title>", "<title>genlab 結果檢視（可攜版）</title>", 1
    )
    portable = portable.replace(
        "本頁由 <code>scripts/aggregate.py</code> 從 <code>results/</code> 產生，請勿手動編輯。",
        "本頁由 <code>scripts/aggregate.py</code> 從 <code>results/</code> 產生，請勿手動編輯。"
        "這是<strong>可攜版</strong>：所有圖片已內嵌，單一檔案即可離線觀看，"
        "適合傳到手機或其他裝置。",
        1,
    )
    path = FIGURES_DIR / "portable.html"
    path.write_text(portable, encoding="utf-8")
    return path


EPOCH_TIME_WARNING_RATIO = 1.3


def training_summary_paths() -> list[Path]:
    """兩個矩陣的訓練摘要（`results/train/` 與 `results/phase8/ablation/train/`），依檔名排序；自編碼器的摘要沒有 `epoch_seconds`。"""
    directories = [directory for directory in (TRAIN_RESULTS_DIR, ABLATION_TRAIN_DIR) if directory.exists()]
    return sorted((path for directory in directories for path in directory.glob("*.json")), key=lambda path: path.name)


def slow_epoch_warnings() -> list[str]:
    """§4.10：最長的 epoch 超過中位數 1.3 倍的訓練紀錄，一筆一行；不畫圖。主矩陣與消融矩陣的訓練摘要都讀。

    一個慢很多的 epoch 幾乎都是同時段有別的負載，它會直接進 `train_seconds`（主表的
    訓練秒數欄）而且不會自己現形——曲線與損失都看不出來，只有逐 epoch 的秒數看得出來。
    從頭慢到尾的訓練這條規則看不到（最長與中位數一起變大），那是 `slowed_throughout_warnings` 的事。
    """
    warnings: list[str] = []
    for path in training_summary_paths():
        epochs = read_json(path).get("epoch_seconds") or []
        if len(epochs) < 2:
            continue
        ordered = sorted(epochs)
        half = len(ordered) // 2
        median = ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2
        slowest = max(epochs)
        if median > 0 and slowest > EPOCH_TIME_WARNING_RATIO * median:
            warnings.append(
                f"警告：{path.name} 最長的 epoch {slowest:.1f} 秒是中位數 {median:.1f} 秒的 "
                f"{slowest / median:.2f} 倍（第 {epochs.index(slowest) + 1} 個 epoch）"
            )
    return warnings


# --------------------------------------------------------------------------------------
# Phase 10：訓練成本（§4.7 第 5 項、§4.10）
# --------------------------------------------------------------------------------------

SLOWED_THROUGHOUT_RATIO = 1.15


def recorded_runs(recipe: str) -> list[dict]:
    """一個配方的記錄訓練，每個種子一筆：`total_seconds`、中位數 epoch 與出處。主矩陣的模型在 `results/train/`，變體在消融目錄。"""
    directory = ABLATION_TRAIN_DIR if recipe in VARIANTS else TRAIN_RESULTS_DIR
    runs = []
    for seed in TRAIN_SEEDS:
        path = directory / f"{recipe}_s{seed}.json"
        if not path.exists():
            continue
        data = read_json(path)
        epochs = data.get("epoch_seconds") or []
        runs.append({
            "train_seed": seed,
            "path": path,
            "total_seconds": data.get("total_seconds"),
            "median_epoch_seconds": statistics.median(epochs) if epochs else None,
        })
    return runs


def train_cost_rows() -> list[dict]:
    """訓練成本表的內容（§4.10）：每個配方一列，依 `registry.trained_recipes()` 的順序；FLOPs 與短跑紀錄缺了就是 None。

    每個記錄種子的比值是它的中位數 epoch 除以短跑最快的計時 epoch。比值大於 1.15 就是那次訓練從頭到尾都比安靜的機器慢；
    取中位數，所以偶發的一個慢 epoch 推不過門檻（那是 1.3 倍警告的事）。
    """
    rows = []
    for recipe in registry.trained_recipes():
        flops_file = TRAIN_COST_FLOPS_DIR / f"{recipe}.json"
        timing_file = TRAIN_COST_TIMING_DIR / f"{recipe}.json"
        timing = read_json(timing_file) if timing_file.exists() else None
        fastest = (timing or {}).get("fastest_epoch_seconds")
        runs = recorded_runs(recipe)
        for run in runs:
            median = run["median_epoch_seconds"]
            run["ratio"] = median / fastest if median and fastest else None
            run["slowed_throughout"] = run["ratio"] is not None and run["ratio"] > SLOWED_THROUGHOUT_RATIO
        rows.append({
            "recipe": recipe,
            "family": registry.spec(recipe).family,
            "flops": read_json(flops_file) if flops_file.exists() else None,
            "timing": timing,
            "runs": runs,
        })
    return rows


def anchor_sentence(batch: dict) -> str:
    """一批短跑的錨點，一句話：參考值與它的出處、批次前後最快的計時 epoch 與偏差、容差與 GPU。"""
    parts = []
    for name, entry in (batch.get("anchors") or {}).items():
        reference = entry.get("reference") or {}
        source = Path(reference["source"]).name if reference.get("source") else "—"
        segments = [f"`{name}` 參考 {num(reference.get('reference_epoch_seconds'), '.2f')} 秒（`{source}` 的中位數 epoch）"]
        for role, word in (("before", "批次前"), ("after", "批次後")):
            item = entry.get(role) or {}
            deviation = item.get("deviation")
            segments.append(
                f"{word} {num(item.get('fastest_epoch_seconds'), '.2f')} 秒" + ("" if deviation is None else f"（{deviation:+.1%}）")
            )
        parts.append("，".join(segments))
    gpu = batch.get("gpu_before") or {}
    gpu_text = f"GPU {gpu.get('name')}、驅動 {gpu.get('driver_version')}，開始前使用率 {gpu.get('utilization.gpu')} %。" if gpu else ""
    tolerance = batch.get("tolerance")
    return (
        f"批次 `{batch.get('batch_id')}`（錨點{'通過' if batch.get('passed') else '未通過'}，"
        f"容差 ±{num(None if tolerance is None else tolerance * 100, '.0f')} %）："
        + "；".join(parts) + "。" + gpu_text
    )


def write_train_cost_tables() -> tuple[Path, Path]:
    """`results/tables/train_cost.{md,csv}`（§4.10）：每個配方的訓練 FLOPs、受控短跑的估計、記錄的秒數與比值。"""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = train_cost_rows()
    lines = [
        "# 訓練成本（plan.md §4.7 第 5 項、§4.10，Phase 10）",
        "",
        "記錄的訓練秒數（訓練摘要的 `total_seconds`，也是主表的訓練秒數欄）是 wall-clock：同一時段別的程式佔用 GPU 或 CPU 都算在裡面，"
        "事後扣不掉。這張表把它和兩個不受那種佔用影響的量擺在一起，記錄值本身不改。",
        "**訓練 FLOPs**：真正的訓練函式跑 2 步與 4 步，FLOPs 差的一半是一步的計算量（前向、反向、GAN 的 n_dis 次 D 步；"
        "優化器與 EMA 不計），乘預算的步數；PFLOPs 是 10^15 FLOPs。**受控短跑**：同一個函式在新的子行程裡跑 1 個暖身 epoch 加 3 個"
        "計時 epoch，最快的計時 epoch × 預算的 epoch 數是無干擾訓練秒數的估計；一批短跑前後各量一次兩個錨點，都在容差內才寫紀錄。",
        "FLOPs 不能換算成秒數：小網路的一步以主機送核心為主，注意力受記憶體頻寬限制，所以兩欄並列、互不換算。",
        f"括號裡的比值是那次記錄的中位數 epoch 除以最快的計時 epoch；超過 {SLOWED_THROUGHOUT_RATIO:g} 標為「整段變慢」：那次訓練從頭到尾"
        "都比安靜的機器慢，比較最長與中位數 epoch 的 1.3 倍警告看不到這種情形。",
        "",
    ]
    batch_ids = sorted({row["timing"]["batch_id"] for row in rows if row["timing"] and row["timing"].get("batch_id")})
    for batch_id in batch_ids:
        path = TRAIN_COST_BATCHES_DIR / f"{batch_id}.json"
        lines.append(anchor_sentence(read_json(path)) if path.exists() else f"批次 `{batch_id}` 的紀錄不在 `{path.as_posix()}`。")
    if not batch_ids:
        lines.append("還沒有受控短跑的紀錄（`scripts/train_cost.py --run`）；量測欄是「—」。")
    lines.append("")

    header = ["配方", "家族", "GFLOPs／步", "訓練 PFLOPs", "最快的計時 epoch（秒）", "計時 epoch 中位數（秒）", "估計訓練秒數",
              "記錄的訓練秒數（比值）"]
    body: list[list[str]] = []
    csv_rows: list[list] = []
    slowed: list[str] = []
    for row in rows:
        flops, timing = row["flops"] or {}, row["timing"] or {}
        train_flops = flops.get("train_flops")
        recorded = []
        for run in row["runs"]:
            note = "" if run["ratio"] is None else f"（{run['ratio']:.2f}" + ("，整段變慢" if run["slowed_throughout"] else "") + "）"
            recorded.append(f"s{run['train_seed']} {num(run['total_seconds'], '.0f')}{note}")
            if run["slowed_throughout"]:
                slowed.append(f"`{row['recipe']}` s{run['train_seed']}")
        body.append([
            f"`{row['recipe']}`", row["family"], num(flops.get("gflops_per_step"), ".4g"),
            num(None if train_flops is None else train_flops / 1e15, ".4g"),
            num(timing.get("fastest_epoch_seconds"), ".2f"), num(timing.get("median_epoch_seconds"), ".2f"),
            num(timing.get("estimated_train_seconds"), ".0f"), "、".join(recorded) or "—",
        ])
        recipe_values = [
            row["recipe"], row["family"], flops.get("gflops_per_step"), train_flops, timing.get("fastest_epoch_seconds"),
            timing.get("median_epoch_seconds"), timing.get("estimated_train_seconds"),
        ]
        for run in row["runs"] or [{}]:
            csv_rows.append([
                *recipe_values, run.get("train_seed"), run.get("total_seconds"), run.get("median_epoch_seconds"),
                run.get("ratio"), run.get("slowed_throughout"),
            ])
    lines += md_table(header, body)
    lines += [
        "",
        (f"整段變慢的記錄（比值 > {SLOWED_THROUGHOUT_RATIO:g}）：" + ("、".join(slowed) if slowed else "沒有") + "。")
        if batch_ids else "整段變慢的判定要有受控短跑的紀錄。",
    ]
    md_path = TABLES_DIR / "train_cost.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "train_cost.csv",
        ["recipe", "family", "gflops_per_step", "train_flops", "fastest_epoch_seconds", "median_epoch_seconds",
         "estimated_train_seconds", "train_seed", "recorded_train_seconds", "recorded_median_epoch_seconds", "ratio",
         "slowed_throughout"],
        csv_rows,
    )
    return md_path, csv_path


def train_cost_section() -> list[str]:
    """檢視頁的 Phase 10 訓練成本表（§4.10）。"""
    out = ["<h2>訓練成本（Phase 10）</h2>"]
    path = TABLES_DIR / "train_cost.md"
    if not path.exists():
        out.append('<p class="empty">尚未產生 <code>train_cost.md</code>。</p>')
        return out
    return out + md_to_html_fragment(path.read_text(encoding="utf-8"))


def slowed_throughout_warnings() -> list[str]:
    """§4.10（Phase 10）：中位數 epoch 超過受控短跑最快 epoch 1.15 倍的記錄，一筆一行——從頭慢到尾，1.3 倍的規則看不到。"""
    return [
        f"警告：{run['path'].name} 的中位數 epoch {run['median_epoch_seconds']:.2f} 秒是受控短跑最快 epoch 的 "
        f"{run['ratio']:.2f} 倍（整段變慢）"
        for row in train_cost_rows()
        for run in row["runs"]
        if run["slowed_throughout"]
    ]


# --------------------------------------------------------------------------------------
# Phase 11：CIFAR-10 先導的表與檢視頁（plan.md §4.7 第 7 項、§4.10）
# --------------------------------------------------------------------------------------

# 方向檢查的 MNIST 數字讀倉庫根目錄的 MNIST 表，不論這支腳本在哪個目錄執行（plan.md §4.7 第 7 項）。
MNIST_TABLES_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"

# 先導的四個擴散設定：(標籤, 模型, 先導的取樣器, MNIST 主表裡同一組權重那一列的 (模型, 取樣器, 步數))。
# 先導一律用 50 步的確定性取樣器；MNIST 的基準、潛空間與 DiT 列是祖先取樣 1000 步，方向檢查的但書就是這一欄。
PILOT_DIFFUSION = [
    ("baseline", "ddpm_unet_pixel", "ddim", ("ddpm_unet_pixel", "ancestral", 1000)),
    ("B", "fm_unet_pixel", "euler", ("fm_unet_pixel", "euler", 50)),
    ("C", "ddpm_unet_latent", "ddim", ("ddpm_unet_latent", "ancestral", 1000)),
    ("D", "ddpm_dit_pixel", "ddim", ("ddpm_dit_pixel", "ancestral", 1000)),
]
# E 與 F：(先導的模型, 取樣器, MNIST 主表的模型)。先導的 E 是高斯似然的變體（plan.md §4.4 的 Phase 11 段落）。
PILOT_E = ("cvae_bern_pixel_sigma", "prior", "cvae_bern_pixel")
PILOT_F = ("cgan_sn_pixel", "direct", "cgan_sn_pixel")
# 先導沒有建的網路（plan.md §1.2：F0 不建）。外推三種子研究時沒有它的速率，所以不算它的格位。
PILOT_NOT_BUILT = ("cgan_mlp2014_pixel",)
# 方向檢查與繼續條件讀的四個指標
DIRECTION_METRICS = {"tstr": "tstr.accuracy", "trts": "trts.accuracy", "fd": "features.fd", "coverage": "features.prdc.coverage"}
# 判定：成立、不成立、數字不全（缺格位、缺表或算不出來）。`.md` 用中文，`.csv` 用英文識別字。
VERDICT_TEXT = {True: "成立", False: "不成立", None: "資料不全"}
VERDICT_KEY = {True: "holds", False: "fails", None: "incomplete"}


def pilot_cell(cells: list[dict], model: str, sampler: str, knob: str, value: float) -> dict | None:
    """先導裡 (模型, 取樣器, 旋鈕值) 的那一格，只看有效的格位；先導只有種子 0，所以至多一格。"""
    for cell in valid_cells(cells):
        if cell["model"] == model and cell["sampler"] == sampler and knob_of(cell) == (knob, value):
            return cell
    return None


def direction_metrics(cell: dict | None) -> dict[str, float | None]:
    return {name: (dig(cell, path_) if cell is not None else None) for name, path_ in DIRECTION_METRICS.items()}


def matched_coverage_gap(diffusion: dict, family: dict, w_main: float) -> tuple[float | None, float | None]:
    """F 的 TSTR 與基準在同一個 coverage 下的差：回傳 (等效 w, TSTR 差)，沿用等效 w 表的反解與內插。

    先導的基準曲線只有 w = 1 與 w_main 兩點；F 的 coverage 落在兩點之外時算不出來，回 (None, None)。
    """
    base = diffusion["baseline"]
    ws = sorted((1.0, w_main))
    if family["coverage"] is None or family["tstr"] is None:
        return None, None
    if any(base[w]["coverage"] is None or base[w]["tstr"] is None for w in ws):
        return None, None
    equivalent = inverse_piecewise_linear([(w, base[w]["coverage"]) for w in ws], family["coverage"])
    if equivalent is None:
        return None, None
    base_tstr, _ = interpolate_at_w([(w, base[w]["tstr"], None) for w in ws], equivalent)
    return equivalent, family["tstr"] - base_tstr


def pilot_findings(cells: list[dict], evaluation) -> dict:
    """方向檢查與第一條繼續條件要的先導數字，與 `mnist_findings` 同一個形狀，兩邊由同一組函式判定。"""
    w_main = evaluation.w_main
    diffusion = {
        label: {w: direction_metrics(pilot_cell(cells, model, sampler, "w", w)) for w in (1.0, w_main)}
        for label, model, sampler, _ in PILOT_DIFFUSION
    }
    e = direction_metrics(pilot_cell(cells, PILOT_E[0], PILOT_E[1], "tau", evaluation.tau_main))
    f = direction_metrics(pilot_cell(cells, PILOT_F[0], PILOT_F[1], "psi", evaluation.psi_main))
    equivalent, gap = matched_coverage_gap(diffusion, f, w_main)
    return {"diffusion": diffusion, "E": e, "F": f, "f_equivalent_w": equivalent, "f_tstr_gap": gap}


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_float(text: str | None) -> float | None:
    return None if text in (None, "") else float(text)


def mnist_findings(evaluation, tables_dir: Path | None = None) -> dict | None:
    """MNIST 的三種子平均，與 `pilot_findings` 同一個形狀：主表給 w_main（與 E、F），未銳利化表給 w = 1，等效 w 表給 F 的 TSTR 差。

    讀倉庫根目錄的 MNIST 表（`MNIST_TABLES_DIR`）；三份表缺任何一份就回 None，方向檢查的 MNIST 欄就寫資料不全。
    """
    directory = tables_dir if tables_dir is not None else MNIST_TABLES_DIR
    main_rows = read_csv_rows(directory / "main_table.csv")
    unsharpened = read_csv_rows(directory / "unsharpened.csv")
    equivalent = read_csv_rows(directory / "equivalent_w.csv")
    if not (main_rows and unsharpened and equivalent):
        return None
    w_main = evaluation.w_main

    def metrics(row: dict | None) -> dict[str, float | None]:
        return {name: (csv_float(row.get(f"{name}_mean")) if row else None) for name in DIRECTION_METRICS}

    def row_of(rows: list[dict], model: str, sampler: str, steps: int | None = None, **values: float) -> dict | None:
        for row in rows:
            if row["model"] != model or row["sampler"] != sampler:
                continue
            if steps is not None and int(row["steps"]) != steps:
                continue
            if all(csv_float(row[key]) == value for key, value in values.items()):
                return row
        return None

    diffusion = {
        label: {
            1.0: metrics(row_of(unsharpened, model, sampler, steps, knob_value=1.0)),
            w_main: metrics(row_of(main_rows, model, sampler, steps, w=w_main)),
        }
        for label, _, _, (model, sampler, steps) in PILOT_DIFFUSION
    }
    gap_row = next(
        (r for r in equivalent if r["model"] == PILOT_F[2] and csv_float(r["knob_value"]) == evaluation.psi_main), None
    )
    return {
        "diffusion": diffusion,
        "E": metrics(row_of(main_rows, PILOT_E[2], PILOT_E[1])),
        "F": metrics(row_of(main_rows, PILOT_F[2], PILOT_F[1])),
        "f_equivalent_w": csv_float(gap_row.get("equivalent_w")) if gap_row else None,
        "f_tstr_gap": csv_float(gap_row.get("tstr_gap")) if gap_row else None,
    }


def extreme_holds(values: dict[str, float | None], label: str, lowest: bool) -> bool | None:
    """`label` 的值是否嚴格低於（或高於）其餘每一個；任何一個缺值回 None。"""
    if any(value is None for value in values.values()):
        return None
    others = [value for key, value in values.items() if key != label]
    return all(values[label] < v for v in others) if lowest else all(values[label] > v for v in others)


def all_clauses(clauses: list[bool | None]) -> bool | None:
    """每個子句都成立才成立；有一個不成立就不成立；其餘（有子句算不出來）是資料不全。"""
    if any(clause is False for clause in clauses):
        return False
    if any(clause is None for clause in clauses):
        return None
    return True


def direction_checks(findings: dict | None, w_main: float) -> list[dict]:
    """plan.md §4.7 第 7 項的五個 MNIST 發現，對一份 findings（先導或 MNIST）逐條判定，附上判定依據的數字。

    「最低」「最高」都在四個擴散設定之間比（基準、B、C、D）；第五條的「E 的 TSTR 最低」在四個擴散設定的 w_main、E 與 F
    之間比，就是主表那幾列。
    """
    labels = [label for label, *_ in PILOT_DIFFUSION]
    w_text = f"{w_main:g}"
    texts = [
        f"銳利化（w 由 1 到 {w_text}）讓每個擴散設定的 coverage 下降、TRTS 上升",
        f"對 w 最不敏感的是潛空間（C）、最敏感的是 DiT（D），以 FD(w = {w_text}) / FD(w = 1) 計",
        f"潛空間（C）的 FD 在 w = {w_text} 最低、在 w = 1 最高",
        f"DiT（D）的 coverage 在 w = {w_text} 最低",
        "F 的 FD 低於 E；E 的 TSTR 最低；F 在同一個 coverage 下的 TSTR 不低於基準的曲線",
    ]
    if findings is None:
        return [{"id": str(i + 1), "finding": text, "holds": None, "numbers": "—"} for i, text in enumerate(texts)]
    d = findings["diffusion"]

    def at(label: str, w: float, metric: str) -> float | None:
        return d[label][w][metric]

    checks = []
    # 1. 銳利化的代價
    clauses, parts = [], []
    for label in labels:
        c1, c2, t1, t2 = at(label, 1.0, "coverage"), at(label, w_main, "coverage"), at(label, 1.0, "trts"), at(label, w_main, "trts")
        clauses.append(None if None in (c1, c2, t1, t2) else (c2 < c1 and t2 > t1))
        parts.append(f"{label} coverage {num(c1, '.3f')}→{num(c2, '.3f')}、TRTS {num(t1)}→{num(t2)}")
    checks.append({"holds": all_clauses(clauses), "numbers": "；".join(parts)})
    # 2. 對 w 的敏感度
    ratios = {}
    for label in labels:
        low, high = at(label, 1.0, "fd"), at(label, w_main, "fd")
        ratios[label] = high / low if (low and high is not None) else None
    checks.append({
        "holds": all_clauses([extreme_holds(ratios, "C", lowest=True), extreme_holds(ratios, "D", lowest=False)]),
        "numbers": "FD 比值 " + "、".join(f"{label} {num(ratios[label], '.2f')}" for label in labels),
    })
    # 3. 潛空間的 FD
    fd_main = {label: at(label, w_main, "fd") for label in labels}
    fd_one = {label: at(label, 1.0, "fd") for label in labels}
    checks.append({
        "holds": all_clauses([extreme_holds(fd_main, "C", lowest=True), extreme_holds(fd_one, "C", lowest=False)]),
        "numbers": f"FD w = {w_text}：" + "、".join(f"{label} {num(fd_main[label], '.2f')}" for label in labels)
        + "；FD w = 1：" + "、".join(f"{label} {num(fd_one[label], '.2f')}" for label in labels),
    })
    # 4. DiT 的 coverage
    coverage_main = {label: at(label, w_main, "coverage") for label in labels}
    checks.append({
        "holds": extreme_holds(coverage_main, "D", lowest=True),
        "numbers": f"coverage w = {w_text}：" + "、".join(f"{label} {num(coverage_main[label], '.3f')}" for label in labels),
    })
    # 5. 家族
    e, f = findings["E"], findings["F"]
    fd_clause = None if e["fd"] is None or f["fd"] is None else f["fd"] < e["fd"]
    tstr_rows = {**{label: at(label, w_main, "tstr") for label in labels}, "E": e["tstr"], "F": f["tstr"]}
    gap = findings["f_tstr_gap"]
    checks.append({
        "holds": all_clauses([fd_clause, extreme_holds(tstr_rows, "E", lowest=True), None if gap is None else gap >= 0]),
        "numbers": (
            f"FD：F {num(f['fd'], '.2f')}、E {num(e['fd'], '.2f')}；TSTR：E {num(e['tstr'])}，其餘最低 "
            f"{num(min((v for k, v in tstr_rows.items() if k != 'E' and v is not None), default=None))}；"
            f"F 的等效 w {num(findings['f_equivalent_w'], '.2f')}、TSTR 差 "
            + (f"{gap * 100:+.2f} pp" if gap is not None else "—（F 的 coverage 不在基準曲線的範圍內，或缺格位）")
        ),
    })
    return [{"id": str(i + 1), "finding": text, **check} for i, (text, check) in enumerate(zip(texts, checks))]


def tstr_range_criterion(findings: dict, ceiling: dict | None, pilot, w_main: float) -> dict:
    """第一條繼續條件：四個擴散設定的 TSTR 全距，在 w = 1 或 w_main，至少 `tstr_range_pp` 個百分點，而且至少是
    真實天花板 std 的 `tstr_range_ceiling_std_multiple` 倍。任一個 w 成立就成立。"""
    std = ceiling.get("accuracy_std") if ceiling else None
    rows = []
    for w in (1.0, w_main):
        values = [findings["diffusion"][label][w]["tstr"] for label, *_ in PILOT_DIFFUSION]
        if std is None or any(value is None for value in values):
            rows.append({"w": w, "range_pp": None, "ceiling_std_pp": None if std is None else std * 100, "holds": None})
            continue
        range_pp, std_pp = (max(values) - min(values)) * 100, std * 100
        holds = range_pp >= pilot.tstr_range_pp and range_pp >= pilot.tstr_range_ceiling_std_multiple * std_pp
        rows.append({"w": w, "range_pp": range_pp, "ceiling_std_pp": std_pp, "holds": holds})
    if any(row["holds"] is True for row in rows):
        holds = True
    elif all(row["holds"] is False for row in rows):
        holds = False
    else:
        holds = None
    return {"per_w": rows, "holds": holds}


def budget_multiplier(model: str, profile) -> int:
    """預算的倍數：預算探針覆寫的 epoch 數除以協定的 epoch 數；非探針是 1。"""
    variant = PILOT_VARIANTS.get(model)
    if variant is None:
        return 1
    return round(dict(variant.overrides)["epochs"] / profile.train.epochs)


def budget_probe(cells: list[dict], profile) -> dict:
    """預算探針：基準在 1×、2×、4×，DiT 在 1×、2×（plan.md §4.5）。

    次序只在兩者都有的預算上比（1× 與 2×）：DiT 沒有 4× 的網路，拿基準的 4× 去比 DiT 的 2× 會把預算差混進次序裡。
    基準的 4× 列看的是它自己在更長的預算下還有沒有變。FD 越低越好，coverage 與 TSTR 越高越好。
    """
    evaluation = profile.evaluation
    ws = (1.0, evaluation.w_main)
    samplers = {model: sampler for _, model, sampler, _ in PILOT_DIFFUSION}
    networks = []
    for label, base in (("baseline", "ddpm_unet_pixel"), ("D", "ddpm_dit_pixel")):
        names = [base] + [name for name, variant in PILOT_VARIANTS.items() if variant.base == base]
        for name in sorted(names, key=lambda n: budget_multiplier(n, profile)):
            path = registry.train_summary_path(name, 0)
            summary = read_json(path) if path is not None and path.exists() else {}
            networks.append({
                "label": label, "model": name, "multiplier": budget_multiplier(name, profile),
                "epochs": summary.get("epochs"), "train_seconds": summary.get("total_seconds"),
                "metrics": {w: direction_metrics(pilot_cell(cells, name, samplers[base], "w", w)) for w in ws},
            })
    multipliers = sorted({network["multiplier"] for network in networks})
    orders = []
    for w in ws:
        for metric, lower_is_better in (("fd", True), ("coverage", False), ("tstr", False)):
            by_budget = {}
            for m in multipliers:
                pair = [next((n for n in networks if n["label"] == label and n["multiplier"] == m), None) for label in ("baseline", "D")]
                if None in pair:
                    by_budget[m] = "unavailable"
                    continue
                a, b = (network["metrics"][w][metric] for network in pair)
                if a is None or b is None:
                    by_budget[m] = None
                elif a == b:
                    by_budget[m] = "tie"
                else:
                    by_budget[m] = "baseline" if (a < b) == lower_is_better else "D"
            compared = [value for value in by_budget.values() if value != "unavailable"]
            changes = None if None in compared else len(set(compared)) > 1
            orders.append({"w": w, "metric": metric, "by_budget": by_budget, "changes": changes})
    if any(order["changes"] is True for order in orders):
        order_changes = True
    elif all(order["changes"] is False for order in orders):
        order_changes = False
    else:
        order_changes = None
    return {"networks": networks, "multipliers": multipliers, "orders": orders, "order_changes": order_changes}


def load_run_matrix():
    """`run_matrix.py` 是評估秒數估計的單一出處（Phase 9 任務 7）；它是腳本不是套件，所以依路徑載入。"""
    import importlib.util

    spec_ = importlib.util.spec_from_file_location("run_matrix", Path(__file__).resolve().parent / "run_matrix.py")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    return module


def study_extrapolation(cells: list[dict], profile) -> dict:
    """第三條繼續條件的數字：三種子的 CIFAR-10 研究要多少 GPU-小時，由先導實測的速率外推。

    研究的組成是 §6 的主矩陣（`build_main_matrix`），E 換成先導的 `cvae_bern_pixel_sigma`，不含先導沒有建的 F0。速率：
    擴散模型每張每 NFE 的生成秒數，取先導裡同一個網路（不含預算探針）各格的平均，祖先取樣格也用它，因為每一步都是同一個
    網路的一次前向；一次前向的取樣器用先導同一個 (模型, 取樣器) 那一格的生成秒數；每格評估秒數用 `run_matrix.py
    --dry-run` 的中位數；訓練是每個網路 1× 預算的秒數乘上種子數，在 m 倍預算下再乘 m（每個網路共用同一個步數預算，
    §4.5），`ae_s0` 與 judge 各一次、不隨預算變。秒數都是 wall-clock。
    """
    evaluation = profile.evaluation
    study = [cell for cell in build_main_matrix(evaluation) if cell.model not in PILOT_NOT_BUILT]
    rename = {PILOT_E[2]: PILOT_E[0]}
    n_images = evaluation.images_per_class * 10

    per_nfe: dict[str, list[float]] = {}
    one_shot: dict[tuple[str, str], float] = {}
    for cell in valid_cells(cells):
        if cell["sampler"] in DIFFUSION_SAMPLERS:
            seconds, nfe = dig(cell, "efficiency.gen_seconds_per_image"), dig(cell, "efficiency.nfe")
            if seconds is not None and nfe and cell["model"] not in PILOT_VARIANTS:
                per_nfe.setdefault(cell["model"], []).append(seconds / nfe)
        elif dig(cell, "efficiency.gen_seconds") is not None:
            one_shot[(cell["model"], cell["sampler"])] = dig(cell, "efficiency.gen_seconds")

    missing: list[str] = []
    groups = {"ancestral": {"cells": 0, "seconds": 0.0}, "ddim_euler": {"cells": 0, "seconds": 0.0}, "one_shot": {"cells": 0, "seconds": 0.0}}
    for cell in study:
        model = rename.get(cell.model, cell.model)
        group = "ancestral" if cell.sampler == "ancestral" else ("ddim_euler" if cell.sampler in DIFFUSION_SAMPLERS else "one_shot")
        groups[group]["cells"] += 1
        if cell.sampler in DIFFUSION_SAMPLERS:
            rates = per_nfe.get(model)
            if not rates:
                missing.append(f"{model} 的生成速率")
                continue
            groups[group]["seconds"] += n_images * cell.nfe * sum(rates) / len(rates)
        else:
            seconds = one_shot.get((model, cell.sampler))
            if seconds is None:
                missing.append(f"{model}-{cell.sampler} 的生成秒數")
                continue
            groups[group]["seconds"] += seconds

    evaluation_seconds = load_run_matrix().measured_evaluation_seconds(CELLS_DIR)
    if evaluation_seconds is None:
        missing.append("每格的評估秒數")
    networks: dict[str, float | None] = {}
    for model in dict.fromkeys(rename.get(cell.model, cell.model) for cell in study):
        path = registry.train_summary_path(model, 0)
        if path is None:  # C-link 沒有自己的訓練
            continue
        networks[model] = read_json(path).get("total_seconds") if path.exists() else None
        if networks[model] is None:
            missing.append(f"{model} 的訓練秒數")
    ae_path, judge_path = TRAIN_RESULTS_DIR / "ae_s0.json", REFERENCE_DIR / "judge.json"
    ae_seconds = read_json(ae_path).get("ae_train_seconds") if ae_path.exists() else None
    judge_seconds = read_json(judge_path).get("train_seconds") if judge_path.exists() else None
    if ae_seconds is None:
        missing.append("ae_s0 的訓練秒數")
    if judge_seconds is None:
        missing.append("judge 的訓練秒數")

    seeds = len(TRAIN_SEEDS)
    network_seconds = sum(value for value in networks.values() if value is not None)
    fixed_seconds = (ae_seconds or 0.0) + (judge_seconds or 0.0)
    generation_seconds = sum(group["seconds"] for group in groups.values())
    evaluation_total = len(study) * evaluation_seconds if evaluation_seconds is not None else None
    budgets = {}
    for m in profile.pilot.budget_multipliers:
        training = m * seeds * network_seconds
        total = None if missing else training + fixed_seconds + generation_seconds + evaluation_total
        budgets[m] = {"training_seconds": training, "total_seconds": total}
    return {
        "cells": len(study), "seeds": seeds, "groups": groups, "evaluation_seconds": evaluation_seconds,
        "evaluation_total_seconds": evaluation_total, "networks": networks, "ae_seconds": ae_seconds,
        "judge_seconds": judge_seconds, "fixed_seconds": fixed_seconds, "generation_seconds": generation_seconds,
        "budgets": budgets, "missing": list(dict.fromkeys(missing)),
    }


def gpu_hours(seconds: float | None) -> str:
    return num(seconds / 3600 if seconds is not None else None, ".2f")


def pilot_reference_rows(profile) -> list[dict]:
    """先導表的參考值與閘門（plan.md §4.10）：每一列 (項目, 數字, MNIST 的門檻, 出處, csv 用的 (item, metric, value, threshold))。

    閘門在先導只記錄、不擋（§4.7 第 7 項），門檻欄寫的是 MNIST 的值，讀者自己比。
    """
    rows: list[dict] = []

    def add(label: str, shown: str, threshold: str, source: str, csv_rows: list[tuple]) -> None:
        rows.append({"label": label, "shown": shown, "threshold": threshold, "source": source, "csv": csv_rows})

    judge_path, ceiling_path, sanity_path = (REFERENCE_DIR / name for name in ("judge.json", "real_ceiling.json", "metric_sanity.json"))
    judge = read_json(judge_path) if judge_path.exists() else {}
    ceiling = read_json(ceiling_path) if ceiling_path.exists() else {}
    sanity = read_json(sanity_path) if sanity_path.exists() else {}
    min_accuracy = profile.judge.min_test_accuracy
    add("judge 測試準確率", num(judge.get("test_accuracy")), f"≥ {min_accuracy:g}", f"`{judge_path.as_posix()}`",
        [("judge", "test_accuracy", judge.get("test_accuracy"), min_accuracy)])
    add("真實天花板（TSTR）", format_pm(ceiling.get("accuracy_mean"), ceiling.get("accuracy_std")), "—", f"`{ceiling_path.as_posix()}`",
        [("real_ceiling", "accuracy_mean", ceiling.get("accuracy_mean"), None), ("real_ceiling", "accuracy_std", ceiling.get("accuracy_std"), None)])
    rvr = ceiling.get("real_vs_real") or {}
    add(f"real-vs-real（{rvr.get('n_per_side', '—')} 對 {rvr.get('n_per_side', '—')}）",
        f"FD {num(rvr.get('fd'), '.2f')}、density {num(dig(rvr, 'prdc.density'), '.3f')}、coverage {num(dig(rvr, 'prdc.coverage'), '.3f')}",
        "—", f"`{ceiling_path.as_posix()}`",
        [("real_vs_real", "fd", rvr.get("fd"), None), ("real_vs_real", "coverage", dig(rvr, "prdc.coverage"), None)])
    add("metric sanity：FD 測試集兩半／雜訊對真實", f"{num(sanity.get('fd_real_vs_real_halves'), '.2f')}／{num(sanity.get('fd_noise_vs_real'), '.1f')}",
        "—", f"`{sanity_path.as_posix()}`",
        [("metric_sanity", "fd_real_vs_real_halves", sanity.get("fd_real_vs_real_halves"), None),
         ("metric_sanity", "fd_noise_vs_real", sanity.get("fd_noise_vs_real"), None)])
    add("metric sanity：τ_mem／null rate", f"{num(sanity.get('tau'))}／{num(sanity.get('null_rate'))}", "null rate 接近 0.01",
        f"`{sanity_path.as_posix()}`",
        [("metric_sanity", "tau", sanity.get("tau"), None), ("metric_sanity", "null_rate", sanity.get("null_rate"), None)])
    quantiles = sanity.get("nn_distance_quantiles") or {}
    shown_quantiles = [(key, value) for key, value in quantiles.items() if key != "n"]
    add("最近鄰距離（真實測試集到訓練集，[0, 1] L2）",
        "、".join(f"{'max' if key == 'max' else 'q' + key} {num(value, '.3f')}" for key, value in shown_quantiles) or "—",
        "—", f"`{sanity_path.as_posix()}`",
        [("nn_distance", f"q{key}" if key != "max" else "max", value, None) for key, value in shown_quantiles])
    rule = sanity.get("mem_hist_max_rule") or {}
    add("`mem_hist_max`",
        f"profile {num(profile.evaluation.mem_hist_max, 'g')}；紀錄用的 {num(sanity.get('mem_hist_max'), 'g')}；"
        f"規則（第 {num((rule.get('quantile') or 0) * 100 if rule else None, 'g')} 百分位無條件進位）{num(rule.get('value'), 'g')}",
        "—", f"`{sanity_path.as_posix()}`",
        [("mem_hist_max", "profile", profile.evaluation.mem_hist_max, None), ("mem_hist_max", "recorded", sanity.get("mem_hist_max"), None),
         ("mem_hist_max", "rule_value", rule.get("value"), None)])

    ae_path = TRAIN_RESULTS_DIR / "ae_s0.json"
    gate = (read_json(ae_path).get("gate") if ae_path.exists() else None) or {}
    thresholds = gate.get("thresholds_pp") or {}
    add("重建閘門：重建影像的 TSTR 與真實天花板的差", f"{num(gate.get('tstr_gap_pp'), '+.2f')} pp", f"≤ {num(thresholds.get('tstr'), 'g')} pp",
        f"`{ae_path.as_posix()}` 的 `gate`", [("reconstruction_gate", "tstr_gap_pp", gate.get("tstr_gap_pp"), thresholds.get("tstr"))])
    add("重建閘門：judge 讀重建影像與讀真實影像的差", f"{num(gate.get('judge_gap_pp'), '+.2f')} pp", f"≤ {num(thresholds.get('judge'), 'g')} pp",
        f"`{ae_path.as_posix()}` 的 `gate`", [("reconstruction_gate", "judge_gap_pp", gate.get("judge_gap_pp"), thresholds.get("judge"))])

    e_path = registry.train_summary_path(PILOT_E[0], 0)
    e_gate = (read_json(e_path).get("gate") if e_path.exists() else None) or {}
    e_thresholds = e_gate.get("thresholds") or {}
    add("G-E(ii)：judge 讀 E 的後驗平均重建", num(e_gate.get("reconstruction_judge_accuracy")), f"≥ {num(e_thresholds.get('judge_accuracy'), 'g')}",
        f"`{e_path.as_posix()}` 的 `gate`",
        [("g_e_ii", "reconstruction_judge_accuracy", e_gate.get("reconstruction_judge_accuracy"), e_thresholds.get("judge_accuracy"))])
    add("G-E(ii)：活躍的潛碼單元", f"{e_gate.get('active_units', '—')} / {e_gate.get('d_z', '—')}", f"≥ {e_thresholds.get('active_units', '—')}",
        f"`{e_path.as_posix()}` 的 `gate`", [("g_e_ii", "active_units", e_gate.get("active_units"), e_thresholds.get("active_units"))])
    f_path = registry.train_summary_path(PILOT_F[0], 0)
    stability = (read_json(f_path).get("fd_stability") if f_path.exists() else None) or {}
    add("G-F(iii)：探針 FD 最後 10 個 epoch 的漂移 B", num(stability.get("drift_b")), f"≤ {num(stability.get('threshold_b'), 'g')}",
        f"`{f_path.as_posix()}` 的 `fd_stability`", [("g_f_iii", "drift_b", stability.get("drift_b"), stability.get("threshold_b"))])
    return rows


def write_pilot_tables(cells: list[dict], profile) -> tuple[Path, Path]:
    """`results/tables/pilot.{md,csv}`（plan.md §4.10）：參考值與閘門、每個先導格位、預算探針、三條繼續條件、
    五個方向檢查與三種子研究的 GPU-小時外推。`.csv` 是長格式，每一列一個數字或一個判定。"""
    evaluation = profile.evaluation
    w_main = evaluation.w_main
    w_text = f"{w_main:g}"
    by_id = {cell.get("cell_id"): cell for cell in cells}
    csv_rows: list[list] = []

    def csv_row(section: str, item: str, metric: str, value, *, budget=None, w=None, threshold=None, verdict=None) -> None:
        csv_rows.append([section, item, budget, w, metric, value, threshold, verdict])

    lines = [
        "# CIFAR-10 先導（Phase 11）",
        "",
        "訓練種子只有 0，每個數字都是單一種子、暫定（plan.md §4.7 第 1 項）。四個擴散設定一律用 50 步的確定性取樣器："
        "基準、潛空間與 DiT 的權重走 DDIM，Flow Matching 走 Euler；這不是 MNIST 主表的協定取樣器。"
        "閘門只記錄、不擋（§4.7 第 7 項）；門檻欄是 MNIST 的值，只供對照。本表由 `aggregate.py` 在 `runs/cifar10/` 從 `results/` 產生，"
        "方向檢查的 MNIST 欄讀倉庫根目錄的 MNIST 表。",
        "",
        "## 參考值與閘門",
        "",
    ]
    reference_rows = pilot_reference_rows(profile)
    lines += md_table(["項目", "數字", "MNIST 的門檻", "出處"], [[r["label"], r["shown"], r["threshold"], r["source"]] for r in reference_rows])
    for row in reference_rows:
        for item, metric, value, threshold in row["csv"]:
            csv_row("reference", item, metric, value, threshold=threshold, verdict="recorded")

    lines += ["", "## 先導格位", ""]
    header = ["cell_id", "軸向", "狀態", *[title for title, _, _ in MAIN_COLUMNS], *[title for title, _, _ in MAIN_SINGLE]]
    table_rows = []
    for matrix_cell in build_matrix(evaluation):
        cell = by_id.get(matrix_cell.cell_id)
        state = "未評估" if cell is None else ("有效" if cell.get("valid", True) else "無效")
        shown = cell if state == "有效" else None
        metric_cells = [num(dig(shown, path_), spec) if shown else "—" for _, path_, spec in MAIN_COLUMNS]
        single_cells = []
        for title, path_, fmt in MAIN_SINGLE:
            value = (per_image_gflops(shown) if title == "GFLOPs/張" else dig(shown, path_)) if shown else None
            single_cells.append("—" if value is None else format_single(fmt, value))
        table_rows.append([f"`{matrix_cell.cell_id}`", matrix_cell.axis, state, *metric_cells, *single_cells])
        verdict = {"有效": "valid", "無效": "invalid", "未評估": "missing"}[state]
        csv_row("cell", matrix_cell.cell_id, "status", None, w=matrix_cell.w, verdict=verdict)
        for title, path_, _ in MAIN_COLUMNS:
            csv_row("cell", matrix_cell.cell_id, CSV_KEYS[title], dig(shown, path_) if shown else None, w=matrix_cell.w)
    lines += md_table(header, table_rows)

    probe = budget_probe(cells, profile)
    lines += ["", "## 預算探針", "",
              "同一個網路從前一個的 `_last.pt` 接著訓練到 2 倍與 4 倍預算（plan.md §4.5）；訓練秒數包含接續之前的 epoch。", ""]
    probe_header = ["網路", "預算", "epoch", "訓練秒數"] + [f"{name} (w = {w:g})" for w in (1.0, w_main) for name in ("FD", "coverage", "TSTR")]
    probe_rows = []
    for network in probe["networks"]:
        values = []
        for w in (1.0, w_main):
            m = network["metrics"][w]
            values += [num(m["fd"], ".2f"), num(m["coverage"], ".3f"), num(m["tstr"])]
            for metric in ("fd", "coverage", "tstr"):
                csv_row("budget_probe", network["model"], metric, m[metric], budget=network["multiplier"], w=w)
        csv_row("budget_probe", network["model"], "train_seconds", network["train_seconds"], budget=network["multiplier"])
        probe_rows.append([f"`{network['model']}`", f"{network['multiplier']}×", str(network["epochs"] or "—"),
                           num(network["train_seconds"], ".0f"), *values])
    lines += md_table(probe_header, probe_rows)
    order_text = {"baseline": "基準較好", "D": "DiT 較好", "tie": "相同", None: "資料不全", "unavailable": "—（DiT 沒有這個預算）"}
    metric_title = {"fd": "FD", "coverage": "coverage", "tstr": "TSTR"}
    lines += ["", "基準與 DiT 在同一個預算下誰較好（FD 越低越好，coverage 與 TSTR 越高越好）：", ""]
    lines += md_table(["w", "指標", *[f"{m}×" for m in probe["multipliers"]], "次序改變"], [
        [f"{order['w']:g}", metric_title[order["metric"]], *[order_text[order["by_budget"][m]] for m in probe["multipliers"]],
         {True: "是", False: "否", None: "資料不全"}[order["changes"]]]
        for order in probe["orders"]
    ])
    for order in probe["orders"]:
        csv_row("budget_probe", "order_baseline_vs_dit", order["metric"], None, w=order["w"],
                verdict={True: "changes", False: "same", None: "incomplete"}[order["changes"]])
    lines += ["", f"**次序隨預算改變：{ {True: '是', False: '否', None: '資料不全'}[probe['order_changes']] }**"
              "（只比兩者都有的預算；基準的 4× 列看它自己在更長的預算下是否還在變）。"]

    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    ceiling = read_json(ceiling_path) if ceiling_path.exists() else None
    findings = pilot_findings(cells, evaluation)
    criterion = tstr_range_criterion(findings, ceiling, profile.pilot, w_main)
    extrapolation = study_extrapolation(cells, profile)
    judge_path = REFERENCE_DIR / "judge.json"
    judge_accuracy = read_json(judge_path).get("test_accuracy") if judge_path.exists() else None
    ae_path = TRAIN_RESULTS_DIR / "ae_s0.json"
    gate = (read_json(ae_path).get("gate") if ae_path.exists() else None) or {}
    pilot_cfg = profile.pilot

    lines += ["", "## 繼續條件（plan.md §4.7 第 7 項，作者 2026-09-16 事先訂定）", ""]
    criteria_rows = []
    for row in criterion["per_w"]:
        threshold = (
            f"≥ {pilot_cfg.tstr_range_pp:g} pp 且 ≥ {pilot_cfg.tstr_range_ceiling_std_multiple:g} × std"
            + (f" = {pilot_cfg.tstr_range_ceiling_std_multiple * row['ceiling_std_pp']:.2f} pp" if row["ceiling_std_pp"] is not None else "")
        )
        criteria_rows.append([
            f"(i) w = {row['w']:g}",
            f"四個擴散設定的 TSTR 全距 {num(row['range_pp'], '.2f')} pp；真實天花板 std {num(row['ceiling_std_pp'], '.2f')} pp",
            threshold, VERDICT_TEXT[row["holds"]],
        ])
        csv_row("criterion", "i", "tstr_range_pp", row["range_pp"], w=row["w"], threshold=pilot_cfg.tstr_range_pp, verdict=VERDICT_KEY[row["holds"]])
        csv_row("criterion", "i", "real_ceiling_std_pp", row["ceiling_std_pp"], w=row["w"],
                threshold=pilot_cfg.tstr_range_ceiling_std_multiple)
    criteria_rows.append(["(i)", "任一個 w 成立就成立", "—", f"**{VERDICT_TEXT[criterion['holds']]}**"])
    csv_row("criterion", "i", "holds", None, verdict=VERDICT_KEY[criterion["holds"]])
    criteria_rows.append([
        "(ii)",
        f"judge 測試準確率 {num(judge_accuracy)}；重建閘門 TSTR 差 {num(gate.get('tstr_gap_pp'), '+.2f')} pp、"
        f"judge 差 {num(gate.get('judge_gap_pp'), '+.2f')} pp",
        "作者依紀錄判定", "待作者判定",
    ])
    csv_row("criterion", "ii", "judge_test_accuracy", judge_accuracy, verdict="author")
    csv_row("criterion", "ii", "reconstruction_tstr_gap_pp", gate.get("tstr_gap_pp"), verdict="author")
    csv_row("criterion", "ii", "reconstruction_judge_gap_pp", gate.get("judge_gap_pp"), verdict="author")
    budgets = extrapolation["budgets"]
    criteria_rows.append([
        "(iii)",
        "三種子研究外推的 GPU-小時：" + "；".join(f"{m}× 預算 {gpu_hours(budgets[m]['total_seconds'])}" for m in budgets)
        + "（組成與速率見下方外推）",
        "作者的上限", "待作者判定",
    ])
    for m in budgets:
        csv_row("criterion", "iii", "gpu_hours", budgets[m]["total_seconds"] / 3600 if budgets[m]["total_seconds"] is not None else None,
                budget=m, verdict="author")
    lines += md_table(["條件", "依據的數字", "門檻", "結果"], criteria_rows)

    mnist = mnist_findings(evaluation)
    pilot_checks = direction_checks(findings, w_main)
    mnist_checks = direction_checks(mnist, w_main)
    lines += ["", "## 方向檢查（一個種子，暫定）", "",
              "MNIST 的五個發現在 CIFAR-10 上是否同向（plan.md §4.7 第 7 項）。MNIST 欄是三種子平均，讀倉庫根目錄的 "
              "`results/tables/main_table.csv`（w = " + w_text + "、E、F）、`unsharpened.csv`（w = 1）與 `equivalent_w.csv`（F 的 TSTR 差）。", ""]
    lines += md_table(["", "發現", "MNIST（三種子）", "MNIST", "CIFAR-10（種子 0）", "CIFAR-10"], [
        [p["id"], p["finding"], m["numbers"], VERDICT_TEXT[m["holds"]], p["numbers"], VERDICT_TEXT[p["holds"]]]
        for p, m in zip(pilot_checks, mnist_checks)
    ])
    for p, m in zip(pilot_checks, mnist_checks):
        csv_row("direction", p["id"], "mnist", None, verdict=VERDICT_KEY[m["holds"]])
        csv_row("direction", p["id"], "cifar10", None, verdict=VERDICT_KEY[p["holds"]])
    lines += ["", "但書：MNIST 的基準、潛空間與 DiT 列是祖先取樣 1000 步，先導是 DDIM-50；MNIST 的 E 是 Bernoulli 似然的 "
              "`cvae_bern_pixel`，先導的 E 是高斯似然的 `cvae_bern_pixel_sigma`；第 5 條的同 coverage 比較，在 MNIST 用基準沿 "
              "`w_grid` 的曲線，在先導只有 w = 1 與 w = " + w_text + " 兩點，F 的 coverage 落在兩點之外時算不出來。"]

    lines += ["", "## 三種子研究的 GPU-小時外推", "",
              f"組成：§6 的主矩陣，E 換成 `cvae_bern_pixel_sigma`、不含先導沒有建的 F0，共 {extrapolation['cells']} 格，"
              f"訓練種子 {extrapolation['seeds']} 個。速率取自先導：擴散模型每張每 NFE 的生成秒數（祖先取樣格也用它）、"
              "一次前向取樣器每格的生成秒數、每格評估秒數的中位數、每個網路 1× 預算的訓練秒數；m 倍預算只放大訓練。"
              "秒數都是 wall-clock，含同一時段其他程式的佔用。", ""]
    groups = extrapolation["groups"]
    extrapolation_rows = [
        [f"訓練：{len(extrapolation['networks'])} 個網路 × {extrapolation['seeds']} 個種子", "—",
         *[gpu_hours(budgets[m]["training_seconds"]) for m in budgets]],
        ["訓練：`ae_s0` 與 judge 各一次", "—", *[gpu_hours(extrapolation["fixed_seconds"]) for _ in budgets]],
        ["生成：祖先取樣", f"{groups['ancestral']['cells']} 格", *[gpu_hours(groups["ancestral"]["seconds"]) for _ in budgets]],
        ["生成：DDIM 與 Euler", f"{groups['ddim_euler']['cells']} 格", *[gpu_hours(groups["ddim_euler"]["seconds"]) for _ in budgets]],
        ["生成：一次前向", f"{groups['one_shot']['cells']} 格", *[gpu_hours(groups["one_shot"]["seconds"]) for _ in budgets]],
        [f"評估：每格 {num(extrapolation['evaluation_seconds'], '.0f')} 秒", f"{extrapolation['cells']} 格",
         *[gpu_hours(extrapolation["evaluation_total_seconds"]) for _ in budgets]],
        ["**合計**", "—", *[f"**{gpu_hours(budgets[m]['total_seconds'])}**" for m in budgets]],
    ]
    lines += md_table(["項目", "格數", *[f"{m}× 預算（GPU-小時）" for m in budgets]], extrapolation_rows)
    if extrapolation["missing"]:
        lines += ["", "合計算不出來，缺：" + "、".join(extrapolation["missing"]) + "。"]
    for name, group in groups.items():
        csv_row("extrapolation", f"generation_{name}", "gpu_hours", group["seconds"] / 3600)
    csv_row("extrapolation", "evaluation", "gpu_hours",
            extrapolation["evaluation_total_seconds"] / 3600 if extrapolation["evaluation_total_seconds"] is not None else None)
    csv_row("extrapolation", "training_fixed", "gpu_hours", extrapolation["fixed_seconds"] / 3600)
    for m in budgets:
        csv_row("extrapolation", "training", "gpu_hours", budgets[m]["training_seconds"] / 3600, budget=m)
        csv_row("extrapolation", "total", "gpu_hours",
                budgets[m]["total_seconds"] / 3600 if budgets[m]["total_seconds"] is not None else None, budget=m)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md_path = TABLES_DIR / "pilot.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(TABLES_DIR / "pilot.csv", ["section", "item", "budget", "w", "metric", "value", "threshold", "verdict"], csv_rows)
    return md_path, csv_path


def pilot_progress_paragraph(cells: list[dict], profile) -> str:
    """CIFAR-10 三個目錄（先導、研究、主資料集）共用的進度段，由 `results/` 推導：訓練了哪些網路、評估了幾格。

    分母是這個目錄自己的矩陣（`build_matrix(profile.evaluation)`），所以三個目錄各自正確；
    兩個矩陣的訓練摘要都讀：變體的摘要放在消融目錄，只讀 `results/train/` 會漏掉它們。
    """
    networks = []
    for directory in (TRAIN_RESULTS_DIR, ABLATION_TRAIN_DIR):
        for path in sorted(directory.glob("*.json")) if directory.exists() else []:
            data = read_json(path)
            networks.append(f"{data['model']}_s{data.get('train_seed')}" if data.get("model") else path.stem)
    valid = sum(1 for cell in cells if cell.get("valid", True))
    trained = "、".join(f"<code>{esc(name)}</code>" for name in networks) if networks else "尚無"
    return (
        f"<p><strong>目前進度：</strong>已訓練 {trained}。已評估 <strong>{len(cells)}/{len(build_matrix(profile.evaluation))}</strong> 個"
        # 研究與主資料集的頁也用這一段，它們的格位不是先導的。
        f"{'先導格位' if run_marker().study == 'pilot' else '格位'}（有效 {valid}）。</p>"
    )


def build_pilot_index(cells: list[dict], profile) -> str:
    """先導的檢視頁（plan.md §4.10）：頁首、先導表、格位瀏覽器（只有 V2）與訓練摘要。只用相對路徑、不連外部資源。"""
    table_path = TABLES_DIR / "pilot.md"
    parts = [
        "<!doctype html>",
        '<html lang="zh-Hant"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>genlab CIFAR-10 先導</title>",
        f"<style>{STYLE}</style></head><body>",
        "<h1>genlab：CIFAR-10 先導（Phase 11）</h1>",
        f'<p class="meta">commit <code>{esc(git_commit())}</code>．產生於 {esc(utc_timestamp())}．'
        "本頁由 <code>scripts/aggregate.py</code> 在 <code>runs/cifar10/</code> 從 <code>results/</code> 產生，請勿手動編輯。</p>",
        pilot_progress_paragraph(cells, profile),
        "<h2>先導表</h2>",
    ]
    if table_path.exists():
        parts += md_to_html_fragment(table_path.read_text(encoding="utf-8"))
    else:
        parts.append('<p class="empty">尚未產生 <code>pilot.md</code>。</p>')
    parts += cell_section(pilot=True)
    parts += training_section((TRAIN_RESULTS_DIR, ABLATION_TRAIN_DIR))
    parts.append("</body></html>")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# Phase 12：CIFAR-10 三種子研究的主表（plan.md §4.7 第 8 項、§4.9 Phase 12、§4.10）
# --------------------------------------------------------------------------------------

# 研究主表的欄位：MAIN_COLUMNS 再插一欄 recall（§4.10 的 Phase 12 段：「recall 與 coverage 並列，
# 兩者不一致的情形要點名」）。coverage 問的是真實樣本自己的 k 近鄰球裡有生成樣本的比例，
# recall 問的是真實樣本落進生成樣本的 k 近鄰球的比例；銳利化常讓兩者往不同方向動。
CIFAR10_STUDY_COLUMNS = [
    ("TSTR", "tstr.accuracy", ".4f"),
    ("TRTS", "trts.accuracy", ".4f"),
    ("FD", "features.fd", ".2f"),
    ("density", "features.prdc.density", ".3f"),
    ("coverage", "features.prdc.coverage", ".3f"),
    ("recall", "features.prdc.recall", ".3f"),
    ("mem_rate", "memorization.mem_rate", ".4f"),
]

# 研究（Phase 12）主表的擴散設定列。與 MNIST 的五個設定一一對應，但 CIFAR-10 的 w 網格走 50 步的確定性取樣器
# （§4.9 Phase 12 第 1 點），所以潛空間與 DiT 各有兩列：協定的 DDIM-50，以及只在 w = 1 與 w_main 跑的祖先取樣——
# 後者是軸向 A 的比較對象，也是與 MNIST 同取樣器的橋。這七列也是研究目錄 w = 1 那張表的列組。
CIFAR10_STUDY_CONFIGURATIONS = [
    ("baseline: ancestral1000", "ddpm_unet_pixel", "ancestral", 1000),
    ("A: ddim50", "ddpm_unet_pixel", "ddim", 50),
    ("B: euler50", "fm_unet_pixel", "euler", 50),
    ("C: latent ddim50", "ddpm_unet_latent", "ddim", 50),
    ("C: latent ancestral1000", "ddpm_unet_latent", "ancestral", 1000),
    ("D: DiT ddim50", "ddpm_dit_pixel", "ddim", 50),
    ("D: DiT ancestral1000", "ddpm_dit_pixel", "ancestral", 1000),
]
# 主資料集（Phase 13 起）的主表：每個擴散設定**兩列**——1000 步的取樣器與 50 步的確定性取樣器（§4.9 Phase 13 第 4 點）；
# Flow Matching 的兩列是 Euler-1000 與 Euler-50，其餘是祖先 1000 與 DDIM-50。
# 列序照軸向排（基準、B、C、D）；矩陣則依各軸向加入的先後（Phase 13 到 15）往後附加，所以兩者的順序不同。
# 這八列也是 w = 1 那張表的列組。
CIFAR10_PRIMARY_CONFIGURATIONS = [
    ("baseline: ancestral1000", "ddpm_unet_pixel", "ancestral", 1000),
    ("A: ddim50", "ddpm_unet_pixel", "ddim", 50),
    ("B: euler1000", "fm_unet_pixel", "euler", 1000),
    ("B: euler50", "fm_unet_pixel", "euler", 50),
    ("C: latent ancestral1000", "ddpm_unet_latent", "ancestral", 1000),
    ("C: latent ddim50", "ddpm_unet_latent", "ddim", 50),
    ("D: DiT ancestral1000", "ddpm_dit_pixel", "ancestral", 1000),
    ("D: DiT ddim50", "ddpm_dit_pixel", "ddim", 50),
]
# Phase 15 的兩個家族：一次前向、沒有第二個取樣器，各一列，在自己旋鈕的主值上（§4.9 Phase 15）。
# 整個列組要與 `build_cifar10_primary_matrix` 的 (模型, 取樣器, 步數) 一致（測試釘住）。
CIFAR10_PRIMARY_ROWS = CIFAR10_PRIMARY_CONFIGURATIONS + [
    ("E: VAE", "cvae_bern_pixel_sigma", "prior", 1),
    ("F: GAN", "cgan_sn_pixel", "direct", 1),
]

CIFAR10_STUDY_ROWS = CIFAR10_STUDY_CONFIGURATIONS + [
    ("E: VAE", "cvae_bern_pixel_sigma", "prior", 1),
    ("F: GAN", "cgan_sn_pixel", "direct", 1),
]

# t(0.975, dof) 的表 `T_975` 在 `genlab.utils`：Phase 18 的診斷腳本開跑前的前提也要用它。


def pooled_seed_std(rows: list[dict], title: str) -> tuple[float | None, int]:
    """一個指標在各列的種子標準差合併：s_p = √(Σ (n_i − 1)·s_i² / Σ (n_i − 1))，回 (s_p, 自由度)。

    合併而不是逐列各用自己的 s：三個種子的 s 本身很不穩（n = 3 時 σ 的 95 % 區間約 0.52σ–6.3σ），
    合併後自由度大得多。代價是假設各配方的種子變異相同，主表的但書寫明這一點。
    """
    numerator, dof = 0.0, 0
    for row in rows:
        mean, std = row["metrics"][title]
        if mean is None or std is None or row["n"] < 2:
            continue
        numerator += (row["n"] - 1) * std**2
        dof += row["n"] - 1
    if dof == 0:
        return None, 0
    return (numerator / dof) ** 0.5, dof


def minimum_resolvable_difference(std: float | None, n_seeds: int, dof: int | None = None) -> float | None:
    """§4.7 第 8 項的 MRD = t(0.975, dof) · s · √(2/n)；dof 預設是兩組各 n 個種子的 2n − 2。"""
    if std is None or n_seeds < 2:
        return None
    dof = 2 * n_seeds - 2 if dof is None else dof
    t = T_975.get(dof, T_975[max(k for k in T_975 if k <= dof)] if dof >= 2 else None)
    if t is None:
        return None
    return t * std * (2.0 / n_seeds) ** 0.5


def _gamma_p(a: float, x: float) -> float:
    """正規化下不完全 gamma P(a, x)：x < a + 1 用級數，其餘用連分數算 Q 再取 1 − Q。

    只為了 χ² 的兩個分位數引入 scipy 不划算（§2.1 的最小依賴），而 t 那種小表在這裡不夠用：
    合併的自由度隨列數與種子數變，寫死一張表遲早會落在表外。
    """
    if x <= 0.0:
        return 0.0
    scale = math.exp(-x + a * math.log(x) - math.lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * scale
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - scale * h


def chi2_quantile(p: float, dof: int) -> float:
    """χ²(dof) 的 p 分位數，對 P(dof/2, q/2) 二分（單調，所以二分一定收斂）。"""
    lo, hi = 0.0, max(10.0, 2.0 * dof)
    while _gamma_p(dof / 2.0, hi / 2.0) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _gamma_p(dof / 2.0, mid / 2.0) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def seed_std_interval(std: float | None, dof: int) -> tuple[float | None, float | None]:
    """s 的 95 % 區間 s·√(dof/χ²_{0.975,dof}) 到 s·√(dof/χ²_{0.025,dof})（常態假設下的 χ² 區間）。

    為什麼報告它（§5 Phase 12 任務 3）：三個種子估出來的 σ 很不穩，單看一個 s 會把
    「分得開／分不開」講得比證據確定。合併之後自由度變大，區間才窄到有意義。
    """
    if std is None or dof < 1:
        return None, None
    return (
        std * (dof / chi2_quantile(0.975, dof)) ** 0.5,
        std * (dof / chi2_quantile(0.025, dof)) ** 0.5,
    )


def expected_epochs(model: str | None, profile) -> int:
    """這個模型在這個目錄該有的訓練預算：目錄的預算，或預算探針變體自己覆寫的 epoch 數（plan.md §4.10 的 Phase 18 段）。"""
    try:
        return registry.config_for(model, profile).train.epochs
    except (ValueError, TypeError):  # 不認得的名字：照目錄的預算查，讓它以「不符」被列出來而不是在這裡丟例外
        return profile.train.epochs


def study_budget_mismatch(cells: list[dict], profile) -> list[str]:
    """每一格 `metadata.config` 記的預算與資料集都要與它該有的相同（plan.md §4.10 的 Phase 12 與 Phase 18 段）。

    這是兩期分目錄之外的第二道保險：cell id 不帶預算，1× 的格位混進 2× 的表不會有任何錯誤訊息，
    但它的 `metadata.config.train.epochs` 說得出來。回傳不相符的 cell_id 與原因。
    「該有的預算」逐格問登錄表：Phase 18 的預算探針是矩陣裡的格位，它們記的是兩倍的 epoch 數，那正是它們該有的。
    """
    problems = []
    for cell in cells:
        epochs = dig(cell, "metadata.config.train.epochs")
        dataset = dig(cell, "metadata.config.data.name")
        expected = expected_epochs(cell.get("model"), profile)
        if epochs != expected or dataset != profile.data.name:
            problems.append(
                f"{cell.get('cell_id')}：記的是 {dataset} / {epochs} 個 epoch，該有的是 {profile.data.name} / {expected}"
            )
    return problems


def axis_c_ceiling(profile) -> dict | None:
    """軸向 C 的資訊上限（§4.9 Phase 12 第 4 點）：重建影像的 TSTR、judge 準確率與 FD，取自 `ae_s0.json` 的 `gate`。

    重建閘門沒過的時候，主表固定列出這一列：潛空間那一列的差距有多少是自編碼器丟掉的資訊，讀者才看得出來。
    """
    path = TRAIN_RESULTS_DIR / "ae_s0.json"
    gate = (read_json(path).get("gate") if path.exists() else None) or {}
    if not gate:
        return None
    return {
        "reconstruction_tstr": gate.get("reconstruction_tstr"),
        "real_ceiling": gate.get("real_ceiling"),
        "tstr_gap_pp": gate.get("tstr_gap_pp"),
        "judge_accuracy": gate.get("judge_accuracy_on_reconstructions"),
        "judge_gap_pp": gate.get("judge_gap_pp"),
        "reconstruction_fd": gate.get("reconstruction_fd"),
        "z_channels": profile.ae.z_channels,
        "passed": gate.get("passed"),
    }


def coverage_recall_note(rows: list[dict]) -> str:
    """把 coverage 與 recall 排序不一致的列點名（§4.10 的 Phase 12 段要求）。

    兩者都是「多樣性」的量，問的都是真實樣本有沒有被生成集合顧到，差別在球是誰的（`feature_metrics.prdc`）：
    coverage 用真實樣本自己的 k 近鄰球、看裡面有沒有生成樣本；recall 用生成樣本的 k 近鄰球、看真實樣本落不落進去，
    所以生成端的離群點撐得大 recall、卻動不了 coverage。只報一個，讀者會以為多樣性只有一種排法。
    （「生成樣本落不落在真實流形上」是 precision 的定義，不是 recall；Phase 12 到 16 產生的表把它寫反了。）
    """
    usable = [r for r in rows if r["metrics"].get("coverage", (None,))[0] is not None
              and r["metrics"].get("recall", (None,))[0] is not None]
    if len(usable) < 2:
        return "coverage 與 recall 的比較需要至少兩列可用的資料。"
    by_coverage = [r["label"] for r in sorted(usable, key=lambda r: -r["metrics"]["coverage"][0])]
    by_recall = [r["label"] for r in sorted(usable, key=lambda r: -r["metrics"]["recall"][0])]
    if by_coverage == by_recall:
        return "coverage 與 recall 在這些列上給出同一個排序，兩種多樣性的讀法在這裡不衝突。"
    flips = [
        f"{r['label']}（coverage 第 {by_coverage.index(r['label']) + 1}、recall 第 {by_recall.index(r['label']) + 1}）"
        for r in usable if by_coverage.index(r["label"]) != by_recall.index(r["label"])
    ]
    return (
        "**coverage 與 recall 的排序不一致**。依 coverage：" + "、".join(by_coverage)
        + "；依 recall：" + "、".join(by_recall) + "。名次不同的列："+ "、".join(flips)
        + "。coverage 問真實樣本自己的鄰域裡有沒有生成樣本、recall 問真實樣本落不落進生成樣本的鄰域，"
        "銳利化通常先傷 recall；只看 coverage 會把這件事讀漏。"
    )


def write_study_main_table(cells: list[dict], profile) -> tuple[Path, Path]:
    """CIFAR-10 研究的主表（§4.10 的 Phase 12 段）：九列在 `w_main` 與在 w = 1，三種子的 mean ± std、MRD 欄，
    以及重建閘門沒過時的軸向 C 上限列。混到別期預算的格位會讓這裡直接拒絕出表。

    主資料集的目錄（Phase 13 起）走同一條路，列組換成每個擴散設定兩列加上 E、F 各一列（§4.10 的 Phase 13–15 段）。"""
    evaluation = profile.evaluation
    primary = run_marker().study == "primary"
    table_rows = CIFAR10_PRIMARY_ROWS if primary else CIFAR10_STUDY_ROWS
    configurations = CIFAR10_PRIMARY_CONFIGURATIONS if primary else CIFAR10_STUDY_CONFIGURATIONS
    mismatch = study_budget_mismatch(valid_cells(cells), profile)
    if mismatch:
        raise SystemExit(
            "主表拒絕產生：有格位的預算或資料集與本期不符（plan.md §4.10 的 Phase 12 段）\n  " + "\n  ".join(mismatch[:10])
        )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    w_main = evaluation.w_main
    tau_main, psi_main = main_knob_value("tau", evaluation), main_knob_value("psi", evaluation)
    if primary:
        lines = [
            f"# CIFAR-10 主表（Phase 13 起，CIFAR-10 為主資料集；三個訓練種子；擴散設定 {knob_text('w', w_main)}、"
            f"E {knob_text('tau', tau_main)}、F {knob_text('psi', psi_main)}）",
            "",
            f"訓練預算 {profile.train.epochs} 個 epoch（{profile.train.epochs * 390:,} 步），judge 的門檻與自編碼器的重建閘門"
            "都依 CIFAR-10 重訂（plan.md §4.9 Phase 13）：judge 的門檻與重建閘門的 TSTR 那一半會擋，重建閘門的 judge 那一半只記錄。每個擴散設定有兩列：1000 步的取樣器（祖先取樣；Flow Matching "
            "是 Euler-1000）與 50 步的確定性取樣器（DDIM-50；Flow Matching 是 Euler-50），同一組權重、同一個操作點；"
            "兩列的差是取樣器，在基準的權重上就是軸向 A。E（VAE）與 F（GAN）是一次前向的家族，沒有 1000 步與 50 步這一對取樣器，"
            "各只有一列（§4.9 Phase 15）；E 的 `gmm` 取樣器在網格裡，不進主表。",
            "",
            "軸向 C 的三個種子共用同一個自編碼器 `ae_s0`（§4.8），所以那兩列的 ± 只含擴散階段的種子變異，不含自編碼器的。",
            "",
            "與 Phase 11／12 的數字相比時：TSTR 與 `mem_rate` 不經過 judge，可直接比較；TRTS、FD 與 PRDC 經過 judge，"
            "而這個目錄的 judge 是重訓的，只能近似比較。",
            "",
            "參數到生成秒數的效率欄取每一列的第一格（種子 0），不是三個種子的平均；訓練秒數與生成秒數是 wall-clock，"
            "含同一時段其他程式對 GPU 的佔用（各格的秒數在 `results/cells/` 的 JSON 與 CHANGELOG）。",
            "",
        ]
    else:
        lines = [
            f"# CIFAR-10 主表（三個訓練種子；擴散設定 {knob_text('w', w_main)}、"
            f"E {knob_text('tau', main_knob_value('tau', evaluation))}、F {knob_text('psi', main_knob_value('psi', evaluation))}）",
            "",
            f"訓練預算 {profile.train.epochs} 個 epoch（{profile.train.epochs * 390:,} 步），是先導的兩倍（plan.md §4.9 Phase 12 第 2 點）；"
            "先導的 1× 紀錄留在 `runs/cifar10/`，兩者不混。w 網格走 50 步的確定性取樣器，祖先取樣只在 w = 1 與 "
            f"{knob_text('w', w_main)}，所以潛空間與 DiT 各有兩列。",
            "",
        ]
    rows = main_table_rows(cells, w_main, evaluation, table_rows, CIFAR10_STUDY_COLUMNS)
    unsharpened = main_table_rows(cells, 1.0, evaluation, configurations, CIFAR10_STUDY_COLUMNS)
    seeds = max((row["n"] for row in rows), default=0)
    # MRD 直接放在 mean ± std 底下（§4.7 第 8 項「主表在 mean ± std 旁報 MRD」）：
    # 它是每個指標一個值、不是每一列一個值，所以是表格最後一列而不是一欄。
    pooled = {title: pooled_seed_std(rows + unsharpened, title) for title, _, _ in CIFAR10_STUDY_COLUMNS}
    mrd_row = [f"**MRD（n = {seeds}，分得開的門檻）**", "—"] + [
        num(minimum_resolvable_difference(pooled[title][0], seeds, pooled[title][1]), spec)
        for title, _, spec in CIFAR10_STUDY_COLUMNS
    ] + ["—"] * len(MAIN_SINGLE)
    # `unsharpened=False`：未銳利化那張表在下面自己畫（研究目錄七列、主資料集目錄八列，都是擴散設定），這裡只要主表與參考列。
    lines += main_table_body(cells, w_main, evaluation, table_rows, unsharpened=False,
                             columns=CIFAR10_STUDY_COLUMNS, footer_rows=[mrd_row])
    lines += ["", f"## 未銳利化操作點（{knob_text('w', 1.0)}）", ""]
    if primary:
        # 這張表只列擴散設定：E 與 F 的主值就是恆等值，主表那兩列已經是未銳利化點（§4.9 Phase 15）；
        # 說明也不提這個目錄沒有的 C-link 列。
        lines += [
            f"同一批擴散網路在 {knob_text('w', 1.0)}（不做 CFG，plan.md §4.2 的恆等值）；上面的主表在銳利化過的 "
            f"{knob_text('w', w_main)}。這張表每個擴散設定同樣是兩列。E 與 F 的主值（{knob_text('tau', tau_main)}、"
            f"{knob_text('psi', psi_main)}）本身就是恆等值，它們在主表的那兩列已經是未銳利化點，這裡不重複。",
            "",
        ]
    else:
        # 與主資料集目錄同一個情形：這張表只列擴散設定（E 與 F 的主值本身就是恆等值），研究目錄也沒有 C-link。
        lines += [
            f"同一批擴散網路在 {knob_text('w', 1.0)}（不做 CFG，plan.md §4.2 的恆等值）；上面的主表在銳利化過的 "
            f"{knob_text('w', w_main)}。E 與 F 的主值（{knob_text('tau', main_knob_value('tau', evaluation))}、"
            f"{knob_text('psi', main_knob_value('psi', evaluation))}）本身就是恆等值，它們在主表的那兩列已經是未銳利化點，這裡不重複。",
            "",
        ]
    lines += main_table_grid(unsharpened, CIFAR10_STUDY_COLUMNS, [])
    lines += ["", coverage_recall_note(rows)]

    lines += ["", "## 可分辨的差距（MRD，plan.md §4.7 第 8 項）", ""]
    mrd_rows = []
    for title, _, spec in CIFAR10_STUDY_COLUMNS:
        std, dof = pooled[title]
        low, high = seed_std_interval(std, dof)
        mrd = minimum_resolvable_difference(std, seeds, dof)
        interval = "—" if low is None else f"{num(low, spec)} – {num(high, spec)}"
        mrd_rows.append([title, num(std, spec), interval, str(dof), num(mrd, spec)])
    lines += md_table(
        ["指標", "合併的種子 std", "s 的 95 % 區間", "自由度", f"MRD（n = {seeds}）"], mrd_rows
    )
    lines += [
        "",
        f"MRD = t(0.975, dof) · s · √(2/n)，s 是各列種子標準差的合併值。兩格的差距要大於 MRD 才稱為分得開。",
        "它是**單一比較**在 α = 0.05 的門檻：沒有對比較次數做校正，也假設各配方的種子變異相同（合併 s 的前提）。",
        "s 的區間是常態假設下的 χ² 區間，提醒這個門檻本身也是估出來的。",
    ]

    ceiling = axis_c_ceiling(profile)
    if ceiling is not None and not ceiling.get("passed"):
        lines += ["", "## 軸向 C 的資訊上限（重建閘門未通過）", ""]
        lines += md_table(
            ["項目", "數字"],
            [
                [f"自編碼器潛碼通道數 z_ch", str(ceiling["z_channels"])],
                ["重建影像的 TSTR（軸向 C 的上限）", f"{num(ceiling['reconstruction_tstr'])}（真實天花板 {num(ceiling['real_ceiling'])}，差 {num(ceiling['tstr_gap_pp'], '+.2f')} pp）"],
                ["judge 讀重建影像", f"{num(ceiling['judge_accuracy'])}（差 {num(ceiling['judge_gap_pp'], '+.2f')} pp）"],
                ["重建影像對真實測試集的 FD", num(ceiling["reconstruction_fd"], ".2f")],
            ],
        )
        lines += [
            "",
            "重建閘門沒過，所以軸向 C 在 CIFAR-10 上不是單一變因的比較：潛空間那兩列與基準的差距裡，",
            "有一部分是自編碼器在第一階段就丟掉的資訊，上面三個數字是那一部分的量。",
        ]

    path = TABLES_DIR / "main_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, write_main_table_csv(rows, w_main)


def build_study_index(cells: list[dict], profile) -> str:
    """研究（Phase 12）與主資料集（Phase 13 起）目錄的檢視頁（§4.10）：頁首、進度、主表、Phase 17 與 18 的表、
    F 系列、V 系列、格位瀏覽器與訓練摘要。只用相對路徑、不連外部資源。"""
    parts = [
        "<!doctype html>",
        '<html lang="zh-Hant"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>genlab CIFAR-10 研究</title>",
        f"<style>{STYLE}</style></head><body>",
        f"<h1>genlab：CIFAR-10{'（主資料集，Phase 13 起）' if run_marker().study == 'primary' else ' 三種子研究（Phase 12）'}，預算 {profile.train.epochs} epoch</h1>",
        f'<p class="meta">commit <code>{esc(git_commit())}</code>．產生於 {esc(utc_timestamp())}．'
        "本頁由 <code>scripts/aggregate.py</code> 從這個執行目錄的 <code>results/</code> 產生，請勿手動編輯。</p>",
        pilot_progress_paragraph(cells, profile),
    ]
    parts += main_table_section()
    # Phase 17 與 Phase 18 的六張表各一節（§4.10）；檔案不存在的不出現，Phase 12 的頁因此不變。
    parts += phase17_table_section("integrator", "Phase 17：軸向 B 的積分器")
    parts += phase17_table_section("combinations", "Phase 17：變因的組合")
    parts += phase17_table_section("dit_guidance", "Phase 17：DiT 的引導分支")
    parts += phase17_table_section("integrator_factors", "Phase 18：相同 NFE 下的網路、階數與離散化")
    parts += phase17_table_section("latent_dit_controls", "Phase 18：潛空間 DiT 的預算探針與 patch 2")
    parts += phase17_table_section("guidance_vector", "Phase 18：引導向量的診斷")
    parts += f_series_section(load_figure_log())
    parts += figure_section(load_figure_log())
    # 研究與主資料集的目錄畫整個 V 系列，格位瀏覽器照 MNIST 的寫法連到 V11、V12（只連存在的檔案）。
    # 所以這裡不傳先導的 `pilot=True`：那會讓頁上寫著「這個目錄只畫 V2」，與實際的圖不符。
    parts += cell_section()
    parts += training_section((TRAIN_RESULTS_DIR, ABLATION_TRAIN_DIR))
    parts.append("</body></html>")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# Phase 17：積分器、變因組合、DiT 的引導分支（plan.md §4.7 第 9 項、§4.10 的 Phase 17 段）
# --------------------------------------------------------------------------------------
#
# 三張表與 F12 到 F14 只在主資料集目錄產生，輸入不齊就各自跳過，所以其餘目錄的輸出不變。
# 判讀準則在格位跑之前就寫進 plan.md；這裡只照規則算，不挑對自己有利的讀法。


def t_critical(dof: int) -> float | None:
    """t(0.975, dof)。表只到 20：更大的自由度取表上最大的那一格（偏保守），與 `minimum_resolvable_difference` 同一條規則。"""
    if dof < 2:
        return None
    return T_975.get(dof, T_975[max(k for k in T_975 if k <= dof)])


def contrast_threshold(std: float | None, n_seeds: int, dof: int, weights: tuple[float, ...]) -> float | None:
    """§4.7 第 9 項的對比門檻 t(0.975, dof) · s · √(Σc²/n)。Σc² = 2（兩組相減）時就是第 8 項的 MRD。"""
    t = t_critical(dof)
    if std is None or t is None or n_seeds < 2:
        return None
    return t * std * (sum(c * c for c in weights) / n_seeds) ** 0.5


def pooled_std(groups: list[list[float]]) -> tuple[float | None, int]:
    """幾組數值的標準差合併：√(Σ 離均差平方和 / Σ (n_i − 1))，回 (s, 自由度)；不到兩個值的組不算。"""
    numerator, dof = 0.0, 0
    for group in groups:
        values = [v for v in group if v is not None]
        if len(values) < 2:
            continue
        mean = sum(values) / len(values)
        numerator += sum((v - mean) ** 2 for v in values)
        dof += len(values) - 1
    if dof == 0:
        return None, 0
    return (numerator / dof) ** 0.5, dof


def phase17_table_section(name: str, title: str) -> list[str]:
    """檢視頁上 Phase 17 的一張表：直接呈現 `results/tables/{name}.md`；檔案不存在就不出這一節。"""
    path = TABLES_DIR / f"{name}.md"
    if not path.exists():
        return []
    return [f"<h2>{esc(title)}</h2>"] + md_to_html_fragment(path.read_text(encoding="utf-8"))


# ---- A：軸向 B 的積分器 ----

# (標籤, 模型, 取樣器)：DDIM 走基準的權重，Euler、Heun 與中點法走同一組 Flow Matching 權重。
INTEGRATOR_FAMILIES = (
    ("DDIM", "ddpm_unet_pixel", "ddim"),
    ("Euler", "fm_unet_pixel", "euler"),
    ("Heun", "fm_unet_pixel", "heun"),
    ("Midpoint", "fm_unet_pixel", "midpoint"),
)
# 二階的取樣器：每一個各自與同 NFE 的 Euler（同權重、同初始雜訊，逐種子配對）及 DDIM（不同的網路）比。
SECOND_ORDER = ("Heun", "Midpoint")
# (欄名, JSON 路徑, 進對比前的轉換, 顯示格式)：TSTR 以百分點計，FD 以 ln FD 進對比（§4.7 第 9 項）。
INTEGRATOR_METRICS = (
    ("TSTR (pp)", "tstr.accuracy", lambda v: 100.0 * v, ".2f"),
    ("ln FD", "features.fd", math.log, ".3f"),
    ("coverage", "features.prdc.coverage", lambda v: v, ".3f"),
)
INTEGRATOR_OUTCOME_TEXT = {
    "closed": "補上：高於 Euler 超過門檻，而且與 DDIM 的差在 MRD 內",
    "not_closed": "沒有補上：與 Euler 的配對差在門檻內或為負",
    "partly": "部分：高於 Euler 超過門檻，但與 DDIM 的差仍超過 MRD",
    "undetermined": "未定：格位還沒有齊",
}


def integrator_groups(cells: list[dict], w: float) -> dict[int, dict[str, list[dict]]]:
    """w 固定時 NFE → 取樣器標籤 → 依種子排序的格位，只含有二階取樣器格位的 NFE。NFE 讀格位自己記的 `efficiency.nfe`。"""
    groups: dict[int, dict[str, list[dict]]] = {}
    for label, model, sampler in INTEGRATOR_FAMILIES:
        for cell in valid_cells(cells):
            nfe = dig(cell, "efficiency.nfe")
            if (cell["model"], cell["sampler"], cell["w"]) == (model, sampler, w) and nfe is not None:
                groups.setdefault(int(nfe), {}).setdefault(label, []).append(cell)
    # 只留步數網格上的那幾個點（§4.7 第 9 項 (a)）：Euler-1000 之類的格位也是同模型同取樣器，但不在比較裡。
    groups = {nfe: by_label for nfe, by_label in groups.items() if any(label in by_label for label in SECOND_ORDER)}
    for by_label in groups.values():
        for group in by_label.values():
            group.sort(key=lambda c: c["train_seed"])
    return groups


def _values(group: list[dict], path_: str, transform) -> list[float]:
    return [transform(dig(c, path_)) for c in group if dig(c, path_) is not None]


def _paired(a: list[dict], b: list[dict], path_: str, transform) -> list[float]:
    """同一個訓練種子的 a − b；只取兩邊都有的種子。"""
    other = {c["train_seed"]: dig(c, path_) for c in b}
    return [
        transform(dig(c, path_)) - transform(other[c["train_seed"]])
        for c in a
        if dig(c, path_) is not None and other.get(c["train_seed"]) is not None
    ]


def integrator_outcome(minus_euler: float | None, paired_threshold: float | None,
                       minus_ddim: float | None, mrd: float | None) -> str:
    """§4.7 第 9 項 (a) 的三種結局；任何一個數字缺了就是未定。"""
    if None in (minus_euler, paired_threshold, minus_ddim, mrd):
        return "undetermined"
    if minus_euler <= paired_threshold:
        return "not_closed"
    return "closed" if abs(minus_ddim) <= mrd else "partly"


def integrator_comparison(groups: dict[int, dict[str, list[dict]]], label: str, path_: str, transform) -> dict:
    """一個二階取樣器在一個指標上的比較，只用它有格位的 NFE。

    配對差的標準差在它的各個 NFE 點上合併；MRD 用 {DDIM, Euler, 它自己} 在那些點上的每一組合併——只合併進入這個比較的組
    （§4.7 第 9 項），所以一個取樣器某一組的種子離散特別大，不會改變另一個取樣器的門檻。
    """
    points_at = sorted(nfe for nfe, by in groups.items() if label in by)
    paired = {nfe: _paired(groups[nfe][label], groups[nfe]["Euler"], path_, transform) for nfe in points_at if "Euler" in groups[nfe]}
    s_d, dof_d = pooled_std(list(paired.values()))
    pooled = {(nfe, name): _values(group, path_, transform)
              for nfe in points_at for name, group in groups[nfe].items() if name in ("DDIM", "Euler", label)}
    s, dof = pooled_std(list(pooled.values()))
    n_seeds = max((len(d) for d in paired.values()), default=0)
    points = {}
    for nfe in points_at:
        means = {name: mean_std(_values(group, path_, transform))[0] for name, group in groups[nfe].items()}
        diffs = paired.get(nfe, [])
        points[nfe] = {
            "paired": diffs, "minus_euler": sum(diffs) / len(diffs) if diffs else None,
            "minus_ddim": means[label] - means["DDIM"] if means.get("DDIM") is not None and means.get(label) is not None else None,
        }
    stds = {key: mean_std(values)[1] for key, values in pooled.items()}
    return {
        "points": points, "paired_std": s_d, "paired_dof": dof_d, "pooled_std": s, "pooled_dof": dof,
        # 配對差的平均是一組數的平均，Σc² = 1；兩個獨立組相減是 2。
        "paired_threshold": contrast_threshold(s_d, n_seeds, dof_d, (1.0,)) if n_seeds else None,
        "mrd": contrast_threshold(s, n_seeds, dof, (1.0, -1.0)) if n_seeds else None,
        # 等變異的前提：種子標準差超過合併值兩倍的組（§4.7 第 9 項要求先回報）
        "wide": sorted(f"{name} NFE {nfe}" for (nfe, name), std in stds.items() if s and std is not None and std > 2 * s),
    }


def integrator_summary(cells: list[dict], w: float) -> dict | None:
    """一個 w 上的積分器比較：每個 NFE 上各取樣器的 mean ± std，與每個二階取樣器依 §4.7 第 9 項 (a) 的判讀。"""
    groups = integrator_groups(cells, w)
    if not groups:
        return None
    summary: dict = {"w": w, "nfe": sorted(groups), "means": {}, "euler_minus_ddim": {}, "samplers": {},
                     "n": {nfe: {label: len(group) for label, group in by.items()} for nfe, by in groups.items()}}
    for title, path_, transform, _ in INTEGRATOR_METRICS:
        summary["means"][title] = {
            nfe: {label: mean_std(_values(group, path_, transform)) for label, group in by.items()} for nfe, by in groups.items()}
        summary["euler_minus_ddim"][title] = {
            nfe: (by["Euler"][0] - by["DDIM"][0] if "Euler" in by and "DDIM" in by else None)
            for nfe, by in summary["means"][title].items()}
    for label in SECOND_ORDER:
        if not any(label in by for by in groups.values()):
            continue
        metrics = {title: integrator_comparison(groups, label, path_, transform) for title, path_, transform, _ in INTEGRATOR_METRICS}
        primary = metrics[INTEGRATOR_METRICS[0][0]]
        with_pairs = [nfe for nfe, point in primary["points"].items() if point["minus_euler"] is not None]
        info: dict = {"metrics": metrics, "primary_nfe": None, "outcome": "undetermined", "check_nfe": None, "check_passed": None}
        if with_pairs:
            first, last = primary["points"][min(with_pairs)], primary["points"][max(with_pairs)]
            info["primary_nfe"] = min(with_pairs)
            info["outcome"] = integrator_outcome(first["minus_euler"], primary["paired_threshold"], first["minus_ddim"], primary["mrd"])
            # 檢核：NFE 最多的那一點兩個積分器都該收斂到同一個地方。只有一個點時沒有這個檢核。
            if len(with_pairs) > 1 and primary["mrd"] is not None:
                info["check_nfe"] = max(with_pairs)
                info["check_passed"] = abs(last["minus_euler"]) <= primary["mrd"]
        summary["samplers"][label] = info
    return summary


def integrator_summaries(cells: list[dict]) -> list[dict]:
    """`w_main` 的步數比較，加上 w = 1 的對照（有格位才有）。"""
    evaluation = get_profile(False).evaluation
    return [s for s in (integrator_summary(cells, w) for w in (evaluation.w_main, 1.0)) if s is not None]


def write_integrator_tables(cells: list[dict]) -> tuple[Path, Path] | tuple[()]:
    """`results/tables/integrator.{md,csv}`（§4.10）：DDIM、Euler 與兩個二階取樣器在相同 NFE 下的比較，與 §4.7 第 9 項 (a) 的結局。"""
    summaries = integrator_summaries(cells) if is_primary_directory() else []
    if not summaries:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 軸向 B 的積分器：相同 NFE 下的 DDIM、Euler、Heun 與中點法（plan.md §4.7 第 9 項 (a)，Phase 17）",
        "",
        "DDIM 跑在基準的權重上，Euler、Heun 與中點法跑在同一組 Flow Matching 的權重上。兩個二階取樣器每步呼叫網路兩次，"
        "所以它們的 N 步與 Euler 的 2N 步 NFE 相同；三者從同一批初始雜訊出發，表上「− Euler」是逐種子的配對差。數字是三個訓練種子的 mean ± std。",
        "**這張表能回答的範圍**：換掉的只有積分的階數。均勻的時間格點、線性路徑與速度目標仍然綁在一起，DDIM 本身也是一階；"
        "結論只能寫成「相同的呼叫次數下，二階積分器有沒有補上差距」，不能寫成「目標函數本身的效果」。",
        "**Heun 那幾列量到的不只是積分階數**：它每一步在兩端取速度，最後一步的修正因此落在 t = 1。沿著路徑，速度場是 (D(x, t) − x)/(1 − t)，"
        "對 x 的依賴隨 1/(1 − t) 變硬；最後一步的預測點已經是去噪後的影像，網路在那裡回傳的不是軌跡的斜率，兩者取平均就在影像裡留下"
        "一部分初始雜訊，大小與步長成正比（plan.md §4.6）。步數少時這一項蓋過積分階數的好處。中點法在每一步的中間取第二次速度，"
        "最大的 t 是 1 − 1/(2N)，不碰 t = 1；它是事先寫明的備案，Heun 的格位照原樣保留。",
        "**門檻**：「− Euler」用配對差的標準差（那個取樣器的各 NFE 點合併）乘 t(0.975)，再除以 √n；「− DDIM」是兩組不同的網路，用 MRD"
        "（DDIM、Euler 與那個取樣器在這個 w 上的每一組合併）。都是單一比較、α = 0.05 的門檻，沒有對比較的次數做校正。",
    ]
    csv_rows: list[list] = []
    for summary in summaries:
        w = summary["w"]
        labels = [label for label, *_ in INTEGRATOR_FAMILIES if any(label in by for by in summary["means"][INTEGRATOR_METRICS[0][0]].values())]
        second = [label for label in SECOND_ORDER if label in summary["samplers"]]
        lines += ["", f"## {knob_text('w', w)}", ""]
        for label in second:
            info = summary["samplers"][label]
            if info["primary_nfe"] is None:
                continue
            text = f"{label}：主要的點是 NFE {info['primary_nfe']}（最少的那一點）：**{INTEGRATOR_OUTCOME_TEXT[info['outcome']]}**。"
            if info["outcome"] == "partly":
                # 「部分」只說與 DDIM 的差超過 MRD，沒有說方向，而二階積分器可能高於也可能低於 DDIM
                # （CHANGELOG 2026-10-06-06）。結局的類別照事前的準則，方向另外照數字寫出來。
                gap = info["metrics"][INTEGRATOR_METRICS[0][0]]["points"][info["primary_nfe"]]["minus_ddim"]
                text += f"方向：{label} {'高於' if gap > 0 else '低於'} DDIM {abs(gap):.2f} pp。"
            if info["check_passed"] is not None:
                verdict = "通過" if info["check_passed"] else "**不通過，先查實作再解讀**"
                text += f"檢核（NFE {info['check_nfe']} 上 {label} 與 Euler 應在 MRD 內）：{verdict}。"
            lines.append(text)
        lines.append("")
        for title, _, _, spec in INTEGRATOR_METRICS:
            lines += [f"### {title}", ""]
            for label in second:
                metric = summary["samplers"][label]["metrics"][title]
                lines.append(
                    f"{label}：配對差的門檻 {num(metric['paired_threshold'], spec)}（合併標準差 {num(metric['paired_std'], spec)}、自由度 {metric['paired_dof']}）；"
                    f"MRD {num(metric['mrd'], spec)}（合併標準差 {num(metric['pooled_std'], spec)}、自由度 {metric['pooled_dof']}）。"
                    + ("" if not metric["wide"] else f"種子標準差超過合併值兩倍的組：{'、'.join(metric['wide'])}，等變異的前提在這裡不成立。")
                )
            header = ["NFE", *labels]
            for label in second:
                header += [f"{label} − Euler（逐種子）", "平均", f"{label} − DDIM"]
            header.append("Euler − DDIM")
            lines += ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            for nfe in summary["nfe"]:
                means = summary["means"][title][nfe]
                row = [str(nfe)] + [format_pm(*means[label], spec) if label in means else "—" for label in labels]
                for label in second:
                    point = summary["samplers"][label]["metrics"][title]["points"].get(nfe)
                    if point is None:
                        row += ["—", "—", "—"]
                        continue
                    row += ["、".join(format(d, "+" + spec) for d in point["paired"]) or "—",
                            num(point["minus_euler"], "+" + spec), num(point["minus_ddim"], "+" + spec)]
                row.append(num(summary["euler_minus_ddim"][title][nfe], "+" + spec))
                lines.append("| " + " | ".join(row) + " |")
                for label in labels:
                    if label not in means:
                        continue
                    point = summary["samplers"][label]["metrics"][title]["points"].get(nfe) if label in second else None
                    metric = summary["samplers"][label]["metrics"][title] if label in second else {}
                    csv_rows.append([w, nfe, title, label, summary["n"][nfe][label], means[label][0], means[label][1],
                                     point and point["minus_euler"], metric.get("paired_threshold") if point else None,
                                     point and point["minus_ddim"], metric.get("mrd") if point else None])
            lines.append("")
    md_path = TABLES_DIR / "integrator.md"
    md_path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "integrator.csv",
        ["w", "nfe", "metric", "sampler", "n_seeds", "mean", "std", "minus_euler", "paired_threshold", "minus_ddim", "mrd"],
        csv_rows,
    )
    return md_path, csv_path


def make_f12(cells: list[dict]) -> dict | None:
    """F12：四個取樣器對 NFE（對數橫軸）。二階取樣器的點與 Euler、DDIM 的點落在同一個橫座標上，因為步數是照 NFE 對齊的。"""
    if not is_primary_directory():
        return None
    evaluation = get_profile(False).evaluation
    main, control = integrator_groups(cells, evaluation.w_main), integrator_groups(cells, 1.0)
    if not main:
        return None
    panels = [("TSTR", "tstr.accuracy", False), ("FD", "features.fd", True), ("coverage", "features.prdc.coverage", False)]
    colours = {"DDIM": "#1f77b4", "Euler": "#2ca02c", "Heun": "#d62728", "Midpoint": "#9467bd"}
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (title, path_, logy) in zip(axes, panels):
        for label, *_ in INTEGRATOR_FAMILIES:
            curve = [(nfe, *seed_mean(by[label], path_)) for nfe, by in sorted(main.items()) if label in by]
            if curve:
                axis.errorbar([nfe for nfe, _, _ in curve], [mean for _, mean, _ in curve],
                              yerr=[std or 0.0 for _, _, std in curve], marker="o", color=colours[label],
                              label=f"{label}, w = {evaluation.w_main:g}", linewidth=1.4, capsize=3)
            points = [(nfe, *seed_mean(by[label], path_)) for nfe, by in sorted(control.items()) if label in by]
            if points:
                # w = 1 的對照：空心點，只在 NFE 最少的那一點；它的 NFE 是有引導時的一半。
                axis.errorbar([nfe for nfe, _, _ in points], [mean for _, mean, _ in points],
                              yerr=[std or 0.0 for _, _, std in points], marker="o", markerfacecolor="white",
                              color=colours[label], linestyle="none", capsize=3, label=f"{label}, w = 1")
        axis.set_xscale("log")
        if logy:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("network calls per image (NFE)", fontsize=8)
        axis.grid(alpha=0.3, which="both")
        axis.tick_params(labelsize=8)
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "integrator.png")
    return {
        "figure_id": "F12",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F12 積分器（{knob_text('w', evaluation.w_main)}，空心點是 w = 1 的對照）。橫軸是每張影像的網路呼叫次數（對數）："
            "Heun 與中點法每步呼叫兩次，所以它們的 N 步與 Euler 2N 步、DDIM 2N 步落在同一個橫座標上。點是三個訓練種子的平均、誤差棒是標準差。"
            "Euler、Heun 與中點法用同一組 Flow Matching 的權重與同一批初始雜訊；DDIM 用基準的權重，它與另外三條線的差仍然含著目標與路徑（§1.2 軸向 B）。"
            "Heun 在步數少的那一端掉下去，不是因為積分階數：它最後一步的修正落在 t = 1，會在影像裡留下與步長成正比的初始雜訊；"
            "中點法不碰 t = 1。判讀見 `results/tables/integrator.md`。"
            + CAPTION_CAVEAT
        ),
    }


# ---- B：變因的組合 ----

# 三個變因各兩個水準；一個角是 (目標, 骨幹, 空間)，由 `registry.spec` 讀出來，不另寫一張對照表。
COMBINATION_FACTORS = (
    ("B", "objective", ("eps", "velocity"), "目標：ε → 速度"),
    ("D", "backbone", ("unet", "dit"), "骨幹：U-Net → DiT"),
    ("C", "space", ("pixel", "latent"), "空間：像素 → 潛空間"),
)
COMBINATION_LEVEL_TEXT = {"eps": "ε", "velocity": "速度", "unet": "U-Net", "dit": "DiT", "pixel": "像素", "latent": "潛空間"}
# 圖例用英文：matplotlib 的預設字型沒有中文字形。
COMBINATION_LEVEL_TEXT_EN = {"eps": "eps", "velocity": "velocity", "unet": "U-Net", "dit": "DiT", "pixel": "pixel", "latent": "latent"}
COMBINATION_METRICS = INTEGRATOR_METRICS  # TSTR（百分點）、ln FD、coverage：同一組轉換


def combination_corners() -> dict[tuple[str, str, str], dict]:
    """(目標, 骨幹, 空間) → 這個角的模型與它那一族 50 步的確定性取樣器（§4.7 第 9 項 (b)）。八個角有七個。"""
    protocol = registry.protocol_cells()  # CIFAR-10 的四個擴散設定是 DDIM-50／Euler-50
    corners: dict[tuple[str, str, str], dict] = {}
    for model in DIFFUSION_MODELS + COMBINATION_MODELS:
        spec = registry.spec(model)
        sampler, steps = protocol.get(model, spec.protocol)
        corners[(spec.objective, spec.backbone, spec.space)] = {"model": model, "sampler": sampler, "steps": steps}
    return corners


def combination_groups(cells: list[dict], w: float) -> dict[tuple[str, str, str], list[dict]]:
    """w 固定時每個角的格位（依種子排序）；沒有格位的角不出現。"""
    good = valid_cells(cells)
    groups = {}
    for key, corner in combination_corners().items():
        group = [c for c in good
                 if (c["model"], c["sampler"], c["steps"], c["w"]) == (corner["model"], corner["sampler"], corner["steps"], w)]
        if group:
            groups[key] = sorted(group, key=lambda c: c["train_seed"])
    return groups


def _corner(base: tuple[str, str, str], **levels: str) -> tuple[str, str, str]:
    names = [name for _, name, _, _ in COMBINATION_FACTORS]
    return tuple(levels.get(name, base[index]) for index, name in enumerate(names))


def combination_contrasts() -> list[dict]:
    """能算的對比：每個變因在另外兩個變因的每一種設定下的效果、兩兩的交互作用、三者合一對加成預測的殘差。

    只列四個（或兩個、五個）角都存在的對比；缺像素的 Flow Matching + DiT，所以每一對變因只剩一個交互作用，三階交互作用不在裡面。
    每個對比是 [(角, 係數), …]；`kind` 是 effect／interaction／residual。
    """
    corners = combination_corners()
    names = [name for _, name, _, _ in COMBINATION_FACTORS]
    contrasts: list[dict] = []
    settings = sorted({key for key in corners})
    for index, (letter, name, (low, high), text) in enumerate(COMBINATION_FACTORS):
        for key in settings:
            if key[index] != low:
                continue
            other = _corner(key, **{name: high})
            if other in corners:
                context = "、".join(COMBINATION_LEVEL_TEXT[key[i]] for i in range(3) if i != index)
                contrasts.append({"kind": "effect", "name": letter, "context": context, "terms": [(other, 1.0), (key, -1.0)]})
    for i in range(3):
        for j in range(i + 1, 3):
            (li, ni, (lo_i, hi_i), _), (lj, nj, (lo_j, hi_j), _) = COMBINATION_FACTORS[i], COMBINATION_FACTORS[j]
            third = 3 - i - j
            for level in COMBINATION_FACTORS[third][2]:
                base = _corner(("eps", "unet", "pixel"), **{names[third]: level})
                four = [(_corner(base, **{ni: hi_i, nj: hi_j}), 1.0), (_corner(base, **{ni: hi_i, nj: lo_j}), -1.0),
                        (_corner(base, **{ni: lo_i, nj: hi_j}), -1.0), (_corner(base, **{ni: lo_i, nj: lo_j}), 1.0)]
                if all(key in corners for key, _ in four):
                    # 名字照 B、C、D 的字母順序排，與 plan.md 的寫法一致（B×C、C×D、B×D）
                    first, second = sorted((li, lj))
                    contrasts.append({"kind": "interaction", "name": f"{first}×{second}",
                                      "context": COMBINATION_LEVEL_TEXT[level], "terms": four})
    full, zero = ("velocity", "dit", "latent"), ("eps", "unet", "pixel")
    singles = [_corner(zero, **{name: levels[1]}) for _, name, levels, _ in COMBINATION_FACTORS]
    if full in corners and all(key in corners for key in singles):
        contrasts.append({"kind": "residual", "name": "三者合一 − 三個單一效果之和", "context": "",
                          "terms": [(full, 1.0)] + [(key, -1.0) for key in singles] + [(zero, 2.0)]})
    return contrasts


def combination_summary(cells: list[dict], w: float) -> dict | None:
    """一個 w 上的七個角與全部對比。標準差只在這個 w 的各個角上合併（§4.7 第 9 項：不跨 w、不沿用主表的）。"""
    groups = combination_groups(cells, w)
    combos = {key for key, corner in combination_corners().items() if corner["model"] in COMBINATION_MODELS}
    if not combos & set(groups):
        return None
    summary: dict = {"w": w, "corners": {}, "metrics": {}}
    for key, group in groups.items():
        summary["corners"][key] = {
            "model": group[0]["model"], "sampler": f"{group[0]['sampler']}{group[0]['steps']}", "n": len(group),
            "gflops_forward": dig(group[0], "efficiency.gflops_forward"), "params": dig(group[0], "efficiency.params"),
        }
    for title, path_, transform, _ in COMBINATION_METRICS:
        values = {key: _values(group, path_, transform) for key, group in groups.items()}
        s, dof = pooled_std(list(values.values()))
        n_seeds = min((len(v) for v in values.values()), default=0)
        stds = {key: mean_std(v)[1] for key, v in values.items()}
        rows = []
        for contrast in combination_contrasts():
            if not all(key in values and values[key] for key, _ in contrast["terms"]):
                continue
            value = sum(c * sum(values[key]) / len(values[key]) for key, c in contrast["terms"])
            threshold = contrast_threshold(s, n_seeds, dof, tuple(c for _, c in contrast["terms"]))
            rows.append({**contrast, "value": value, "threshold": threshold,
                         "resolved": None if threshold is None else abs(value) > threshold})
        summary["metrics"][title] = {
            "means": {key: mean_std(v) for key, v in values.items()}, "pooled_std": s, "pooled_dof": dof, "n_seeds": n_seeds,
            "contrasts": rows,
            # 等變異的前提：哪一個角的種子標準差超過合併值的兩倍（§4.7 第 9 項要求先回報）
            "wide": sorted(key for key, std in stds.items() if s and std is not None and std > 2 * s),
        }
    return summary


def corner_text(key: tuple[str, str, str]) -> str:
    return "＋".join(COMBINATION_LEVEL_TEXT[level] for level in key)


def write_combination_tables(cells: list[dict]) -> tuple[Path, Path] | tuple[()]:
    """`results/tables/combinations.{md,csv}`（§4.10）：七個角沿 w 網格、三個變因的效果、交互作用與它們的門檻。"""
    if not is_primary_directory():
        return ()
    evaluation = get_profile(False).evaluation
    summaries = [s for s in (combination_summary(cells, w) for w in evaluation.w_grid) if s is not None]
    if not summaries:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    corners = combination_corners()
    primary_ws = (1.0, evaluation.w_main)
    lines = [
        "# 變因的組合：目標 × 骨幹 × 空間的七個角（plan.md §4.7 第 9 項 (b)，Phase 17）",
        "",
        "軸向 B、C、D 各自只換一個變因。這張表加上三個同時換兩個或三個變因的配方，問兩件事：同一個變因在另一個情境下的效果是否相同，"
        "兩個變因一起換的效果是否等於各自效果的和。每個角都在它那一族 50 步的確定性取樣器上（ε 模型是 DDIM-50，速度模型是 Euler-50），"
        "數字是三個訓練種子的 mean ± std。",
        "**讀這張表之前**：(1) 八個角缺像素空間的 Flow Matching + DiT，所以目標與骨幹的交互作用只能在潛空間裡估，三個變因的三階交互作用無法估計。"
        "(2) 潛空間的四個配方共用同一個自編碼器，跨空間的對比都以這一個自編碼器為條件。"
        "(3) 潛空間 DiT 用 patch 1：它對 U-Net 的前向計算量比與像素空間的不同（見下表），骨幹在潛空間的效果帶著這個差別。"
        + ("(4) 潛空間 DiT 的預算探針（種子 0，兩倍的預算）在 `latent_dit_controls` 表；這張表的格位都在原來的預算上。"
           if any(c["model"] == "ddpm_dit_latent_b8" for c in valid_cells(cells))
           else "(4) 潛空間 DiT 沒有預算探針，它在這個預算下是否收斂沒有量過。") +
        "(5) 目標的效果是在 50 步的取樣器上比的，兩個取樣器隨步數收斂的速度不同，這個差別也在裡面。",
        "**門檻**：t(0.975) × 合併標準差 × √(Σc²/n)，標準差只在同一個 w 的七個角上合併。單一效果是兩個角相減（Σc² = 2，就是 MRD），"
        "交互作用是四個角的對比（Σc² = 4），三者合一對加成預測的殘差是五個角（Σc² = 8）。在門檻內只表示「小於可分辨的大小」，不表示效果相加。"
        f"主要的對比事先指定為 TSTR 在 {knob_text('w', 1.0)} 與 {knob_text('w', evaluation.w_main)} 上的三個交互作用；其餘是描述性的。",
        "",
        "## 七個角",
        "",
        "| 角（目標＋骨幹＋空間） | 模型 | 取樣器 | 參數 | GFLOPs／前向 |",
        "|---|---|---|---|---|",
    ]
    reference = summaries[0]["corners"]
    for key in sorted(corners):
        info = reference.get(key)
        lines.append(
            f"| {corner_text(key)} | `{corners[key]['model']}` | {corners[key]['sampler']}{corners[key]['steps']} | "
            f"{num(info and info['params'], ',d')} | {num(info and info['gflops_forward'], '.4f')} |"
        )
    ratios = []
    for space in ("pixel", "latent"):
        unet, dit = reference.get(("eps", "unet", space)), reference.get(("eps", "dit", space))
        if unet and dit and unet["gflops_forward"] and dit["gflops_forward"]:
            ratios.append(f"{COMBINATION_LEVEL_TEXT[space]} {dit['gflops_forward'] / unet['gflops_forward']:.2f}")
    if ratios:
        lines += ["", f"DiT 對 U-Net 的前向計算量比：{'、'.join(ratios)}。"]
    csv_rows: list[list] = []
    for summary in summaries:
        w = summary["w"]
        primary = w in primary_ws
        lines += ["", f"## {knob_text('w', w)}" + ("（主要的對比在這個 w 上）" if primary else ""), ""]
        header = "| 角 | " + " | ".join(title for title, *_ in COMBINATION_METRICS) + " |"
        lines += [header, "|---|" + "---|" * len(COMBINATION_METRICS)]
        for key in sorted(summary["corners"]):
            cells_of = []
            for title, _, _, spec in COMBINATION_METRICS:
                mean, std = summary["metrics"][title]["means"][key]
                cells_of.append(format_pm(mean, std, spec))
                csv_rows.append([w, "corner", corner_text(key), "", title, mean, std, None, None, summary["corners"][key]["n"]])
            lines.append(f"| {corner_text(key)} (n={summary['corners'][key]['n']}) | " + " | ".join(cells_of) + " |")
        for title, _, _, spec in COMBINATION_METRICS:
            metric = summary["metrics"][title]
            lines += [
                "",
                f"**{title}** 的對比（合併標準差 {num(metric['pooled_std'], spec)}、自由度 {metric['pooled_dof']}）："
                + ("" if not metric["wide"] else
                   " 種子標準差超過合併值兩倍的角：" + "、".join(corner_text(key) for key in metric["wide"]) + "，等變異的前提在這裡不成立。"),
                "",
                "| 對比 | 情境 | 值 | 門檻 | 超過門檻 |",
                "|---|---|---|---|---|",
            ]
            for row in metric["contrasts"]:
                kind = {"effect": "效果", "interaction": "交互作用", "residual": "殘差"}[row["kind"]]
                flag = "—" if row["resolved"] is None else ("是" if row["resolved"] else "否")
                lines.append(f"| {kind} {row['name']} | {row['context'] or '—'} | {num(row['value'], '+' + spec)} | "
                             f"{num(row['threshold'], spec)} | {flag} |")
                csv_rows.append([w, row["kind"], row["name"], row["context"], title, row["value"], None,
                                 row["threshold"], row["resolved"], metric["n_seeds"]])
    md_path = TABLES_DIR / "combinations.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "combinations.csv",
        ["w", "kind", "name", "context", "metric", "value", "std", "threshold", "resolved", "n_seeds"], csv_rows,
    )
    return md_path, csv_path


def make_f13(cells: list[dict]) -> dict | None:
    """F13：七個角的 w 曲線（像素一欄、潛空間一欄），與三個交互作用對它們的門檻。上列 TSTR，下列 ln FD。"""
    if not is_primary_directory():
        return None
    evaluation = get_profile(False).evaluation
    summaries = [s for s in (combination_summary(cells, w) for w in evaluation.w_grid) if s is not None]
    if not summaries:
        return None
    rows = [COMBINATION_METRICS[0], COMBINATION_METRICS[1]]
    figure, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for axis_row, (title, _, _, _) in zip(axes, rows):
        for column, space in enumerate(("pixel", "latent")):
            axis = axis_row[column]
            for key in sorted(combination_corners()):
                if key[2] != space:
                    continue
                curve = [(s["w"], *s["metrics"][title]["means"][key]) for s in summaries if key in s["metrics"][title]["means"]]
                if not curve:
                    continue
                colour, marker = MODEL_STYLE.get(combination_corners()[key]["model"], DEFAULT_STYLE)
                axis.errorbar([w for w, _, _ in curve], [mean for _, mean, _ in curve], yerr=[std or 0.0 for _, _, std in curve],
                              marker=marker, color=colour, linewidth=1.4, capsize=3,
                              label=f"{COMBINATION_LEVEL_TEXT_EN[key[0]]} + {COMBINATION_LEVEL_TEXT_EN[key[1]]}")
            axis.set_title(f"{title}: {space} space", fontsize=10)
            axis.set_xlabel("guidance weight w", fontsize=8)
            axis.grid(alpha=0.3)
            axis.tick_params(labelsize=8)
            axis.legend(fontsize=7)
        axis = axis_row[2]
        names = [row["name"] for row in summaries[0]["metrics"][title]["contrasts"] if row["kind"] == "interaction"]
        for name, colour in zip(names, ("#1f77b4", "#ff7f0e", "#2ca02c")):
            points = [(s["w"], row["value"], row["threshold"]) for s in summaries
                      for row in s["metrics"][title]["contrasts"] if row["kind"] == "interaction" and row["name"] == name]
            axis.plot([w for w, _, _ in points], [value for _, value, _ in points], marker="o", color=colour, linewidth=1.4, label=name)
            axis.fill_between([w for w, _, _ in points], [-(t or 0.0) for _, _, t in points], [(t or 0.0) for _, _, t in points],
                              color=colour, alpha=0.08)
        axis.axhline(0.0, color="#555", linewidth=0.8)
        axis.set_title(f"{title}: interactions (band = threshold)", fontsize=10)
        axis.set_xlabel("guidance weight w", fontsize=8)
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "combinations.png")
    return {
        "figure_id": "F13",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F13 變因的組合。左兩欄是七個角沿 w 網格的曲線（像素空間一欄、潛空間一欄；上列 TSTR 以百分點計，下列 ln FD），"
            "每個角都在它那一族 50 步的確定性取樣器上，點是三個訓練種子的平均、誤差棒是標準差。右欄是三個交互作用對 w："
            "線落在同色的帶子裡表示交互作用小於可分辨的大小（不等於效果相加），帶子的半寬是各個 w 自己的門檻。"
            "八個角缺像素空間的 Flow Matching + DiT，所以目標與骨幹的交互作用只在潛空間裡有。但書與數字見 `results/tables/combinations.md`。"
            + CAPTION_CAVEAT
        ),
    }


# ---- C：DiT 的引導分支 ----

# 判讀用的指標（§4.7 第 9 項 (c)）：ln FD 為主，coverage 與 TSTR 並列。交換紀錄與格位 JSON 的欄位相同。
GUIDANCE_METRICS = (
    ("ln FD", lambda r: math.log(r["features"]["fd"]), ".3f"),
    ("coverage", lambda r: r["features"]["prdc"]["coverage"], ".3f"),
    ("TSTR (pp)", lambda r: 100.0 * r["tstr"]["accuracy"], ".2f"),
)
GUIDANCE_VERDICT_TEXT = {
    "unconditional": "差距在無條件分支",
    "conditional": "差距在條件分支",
    "inseparable": "兩者都有或分不開，照數字報告",
    "undetermined": "未定：跨骨幹的集合還沒有紀錄",
}
BACKBONE_TEXT = {"unet": "U-Net", "dit": "DiT"}


def guidance_records(kind: str) -> dict[str, dict]:
    """`results/phase17/dit_guidance/{branches,swaps}/` 的紀錄，鍵是檔名（不含副檔名）。"""
    directory = DIT_GUIDANCE_DIR / kind
    return {path.stem: read_json(path) for path in sorted(directory.glob("*.json"))} if directory.exists() else {}


def branch_statistics(record: dict) -> dict[int, dict]:
    """一份內積紀錄 → 每個時間步的導出量（每維平均）。全部由 `guidance_branches` 的兩個恆等式算出。

    `power`：同網路的引導向量大小，各骨幹對網路取平均。`reproducible`：同骨幹、不同種子的兩個引導向量的內積——
    兩個獨立訓練的網路都同意的那一部分；`power` 減它就是只屬於單一網路的部分。`agreement`：跨骨幹的引導向量的
    餘弦（以各自的 `power` 正規化）。`between`／`within`：同一種分支在兩個骨幹之間、在同骨幹的種子之間差多少。
    `error`：預測減實際雜訊的大小，只有真實影像的紀錄才有。
    """
    labels = record["labels"]
    networks = {backbone: sorted({name.split(":")[0] for name in labels if name.startswith(backbone)}) for backbone in guidance.BACKBONES}
    pair = lambda name: (f"{name}:cond", f"{name}:uncond")  # noqa: E731

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    stats: dict[int, dict] = {}
    for t in record["timesteps"]:
        gram = record["gram"][str(t)]
        row: dict = {"power": {}, "reproducible": {}, "within": {}, "between": {}, "error": {}}
        for backbone, names in networks.items():
            row["power"][backbone] = mean([guidance.difference_power(gram, labels, *pair(name)) for name in names])
            row["reproducible"][backbone] = mean([
                guidance.guidance_inner(gram, labels, pair(a), pair(b)) for a in names for b in names if a != b])
            for branch in guidance.BRANCHES:
                row["within"][(backbone, branch)] = mean([
                    guidance.difference_power(gram, labels, f"{a}:{branch}", f"{b}:{branch}") for a in names for b in names if a < b])
                if guidance.NOISE_LABEL in labels:
                    row["error"][(backbone, branch)] = mean([
                        guidance.difference_power(gram, labels, f"{name}:{branch}", guidance.NOISE_LABEL) for name in names])
        unet, dit = networks["unet"], networks["dit"]
        for branch in guidance.BRANCHES:
            row["between"][branch] = mean([
                guidance.difference_power(gram, labels, f"{a}:{branch}", f"{b}:{branch}") for a in unet for b in dit])
        inner = mean([guidance.guidance_inner(gram, labels, pair(a), pair(b)) for a in unet for b in dit])
        scale = (row["power"]["unet"] or 0.0) * (row["power"]["dit"] or 0.0)
        row["agreement"] = inner / scale**0.5 if inner is not None and scale > 0 else None
        stats[int(t)] = row
    return stats


def equivalent_w(curve: list[tuple[float, float]], value: float) -> float | None:
    """U-Net 的曲線（w 遞增）在極值之後的那一段上，值等於 `value` 的 w（線性內插）；超出那一段就是 None。

    FD 在某個 w 最低、coverage 在某個 w 最高，之後都是單調的；DiT 在引導之下的格位落在那一段才有對應的 w。
    """
    values = [v for _, v in curve]
    rising = values[-1] > values[0]
    start = values.index(min(values) if rising else max(values))
    for (w0, v0), (w1, v1) in zip(curve[start:], curve[start + 1:]):
        if min(v0, v1) <= value <= max(v0, v1) and v0 != v1:
            return w0 + (w1 - w0) * (value - v0) / (v1 - v0)
    return None


def guidance_summary(cells: list[dict]) -> dict | None:
    """C 的全部判讀：每個 w 的 λ、有效性與歸因，跨網路配對的代價，以及 DiT 每個格位在 U-Net 曲線上的等效 w。"""
    swaps = guidance_records("swaps")
    by_id = {c["cell_id"]: c for c in valid_cells(cells) if "cell_id" in c}
    sets = guidance.swap_sets()
    if not swaps:
        return None
    lambdas = {title: guidance.set_lambdas(sets, swaps, by_id, value) for title, value, _ in GUIDANCE_METRICS}
    validity = guidance.validity_by_w(sets, lambdas["ln FD"])
    summary: dict = {"ws": {}, "lambdas": lambdas, "sets": sets}
    primary_title, primary_value, _ = GUIDANCE_METRICS[0]
    for w in sorted({item.w for item in sets}):
        pure = {backbone: [by_id[i] for i in (guidance.pure_cell_id(backbone, seed, w) for seed in TRAIN_SEEDS) if i in by_id]
                for backbone in guidance.BACKBONES}
        groups = [[primary_value(c) for c in group] for group in pure.values()]
        std, dof = pooled_std(groups)
        mrd = contrast_threshold(std, len(TRAIN_SEEDS), dof, (1.0, -1.0))
        gap = (sum(groups[1]) / len(groups[1]) - sum(groups[0]) / len(groups[0])) if all(groups) else None
        cross = {cond: [lambdas[primary_title][s.set_id] for s in sets
                        if s.w == w and s.kind == "cross" and s.cond == cond and s.set_id in lambdas[primary_title]]
                 for cond in guidance.BACKBONES}
        penalty = {}
        for backbone in guidance.BACKBONES:
            controls = [s for s in sets if s.w == w and s.kind == "control" and s.cond == backbone and s.set_id in swaps]
            penalty[backbone] = {
                title: (sum(value(swaps[s.set_id]) - value(by_id[s.reference_cell]) for s in controls) / len(controls)
                        if controls and all(s.reference_cell in by_id for s in controls) else None)
                for title, value, _ in GUIDANCE_METRICS
            }
        valid = validity.get(w)
        summary["ws"][w] = {
            "gap": gap, "mrd": mrd, "precondition": None if gap is None or mrd is None else abs(gap) > mrd,
            "valid": valid, "leverage": guidance.leverage(w), "penalty": penalty,
            "verdict": guidance.attribution(cross["unet"], cross["dit"], w) if valid else None,
            "x1": cross["unet"], "x2": cross["dit"],
        }
    # 等效 w：DiT 在每個 w 的格位，相當於 U-Net 的曲線上的哪個 w（由既有格位內插，不花 GPU）
    evaluation = get_profile(False).evaluation
    equivalents = []
    for title, value, _ in GUIDANCE_METRICS[:2]:
        curves = {}
        for backbone in guidance.BACKBONES:
            points = []
            for w in evaluation.w_grid:
                group = [by_id[i] for i in (guidance.pure_cell_id(backbone, seed, w) for seed in TRAIN_SEEDS) if i in by_id]
                if group:
                    points.append((w, sum(value(c) for c in group) / len(group)))
            curves[backbone] = points
        for w, dit_value in curves["dit"]:
            if w > 1.0 and len(curves["unet"]) > 1:
                matched = equivalent_w(curves["unet"], dit_value)
                equivalents.append({"metric": title, "w": w, "equivalent_w": matched,
                                    "multiplier": None if matched is None else (matched - 1.0) / (w - 1.0)})
    summary["equivalents"] = equivalents
    return summary


def write_dit_guidance_tables(cells: list[dict]) -> tuple[Path, Path] | tuple[()]:
    """`results/tables/dit_guidance.{md,csv}`（§4.10）：分支紀錄的導出量、每一組交換的 λ、有效性與歸因。"""
    if not is_primary_directory():
        return ()
    branches = guidance_records("branches")
    summary = guidance_summary(cells)
    if not branches and summary is None:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows: list[list] = []
    lines = [
        "# DiT 的引導分支：差距在條件分支、無條件分支，還是引導向量本身（plan.md §4.7 第 9 項 (c)，Phase 17）",
        "",
        "用基準（U-Net）與 DiT 各三個種子的既有權重，不訓練任何網路；這些集合與紀錄不在矩陣裡，不進主表。",
        "**分支交換**：條件分支取自一個網路、無條件分支取自另一個（下一個種子），DDIM-50，初始雜訊與條件網路自己的純格位相同。"
        "「對照」的兩個分支同骨幹，「跨骨幹」的不同。λ 把每一組放在兩個純模型之間：0 像純 U-Net，1 像純 DiT；"
        "以條件網路的純格位為起點，離開起點的距離以兩個純模型的種子平均之差為單位，指標是 ln FD（coverage 與 TSTR 並列）。",
        "**讀法**：(1) 交換後的預測等於「條件那一邊的純模型」加上 (w − 1) 倍的無條件分歧，所以天生比較像條件那一邊；"
        "兩個分支差得一樣多時，換掉無條件分支只會移動 b = (w − 1)/(2w − 1)。(2) 有效性：兩個骨幹的對照，λ 的平均都要留在自己那一端的 1/3 以內；"
        "不成立的 w 不跑跨骨幹的集合。(3) 歸因：X₁（條件 U-Net、無條件 DiT）≥ 2/3 而且 X₂（條件 DiT、無條件 U-Net）≤ 1/3 是「無條件分支」；"
        "X₁ ≤ b/2 而且 X₂ ≥ 1 − b/2 是「條件分支」；其他情形不歸因到單一分支。每個判定還要求三組配對都在界線的同一側。"
        "(4) 三組配對共用網路，不是獨立的重複，所以下面逐組列出。",
    ]
    if summary is not None:
        for w, info in summary["ws"].items():
            lines += ["", f"## 分支交換，{knob_text('w', w)}", ""]
            state = {True: "通過", False: "**不通過：這個 w 不跑跨骨幹的集合**", None: "未定（對照還沒有齊）"}[info["valid"]]
            precondition = {True: "成立", False: "**不成立**", None: "未定"}[info["precondition"]]
            lines.append(f"兩個純模型的 ln FD 差 {num(info['gap'], '+.3f')}，MRD {num(info['mrd'], '.3f')}：前提（差距超過 MRD）{precondition}。"
                         f"有效性：{state}。b = {info['leverage']:.3f}。")
            if info["verdict"] is not None:
                lines.append(f"歸因：**{GUIDANCE_VERDICT_TEXT[info['verdict']]}**（X₁ 的平均 "
                             f"{num(sum(info['x1']) / len(info['x1']) if info['x1'] else None, '.3f')}，X₂ 的平均 "
                             f"{num(sum(info['x2']) / len(info['x2']) if info['x2'] else None, '.3f')}）。")
            lines += ["", "| 集合 | 種類 | 條件分支 | 無條件分支 | " + " | ".join(f"λ（{title}）" for title, *_ in GUIDANCE_METRICS) + " |",
                      "|---|---|---|---|" + "---|" * len(GUIDANCE_METRICS)]
            for item in summary["sets"]:
                if item.w != w:
                    continue
                values = [summary["lambdas"][title].get(item.set_id) for title, *_ in GUIDANCE_METRICS]
                if all(v is None for v in values):
                    continue
                kind = "對照" if item.kind == "control" else "跨骨幹"
                lines.append(f"| `{item.set_id}` | {kind} | {BACKBONE_TEXT[item.cond]} s{item.cond_seed} | "
                             f"{BACKBONE_TEXT[item.uncond]} s{item.uncond_seed} | " + " | ".join(num(v, ".3f") for v in values) + " |")
                for (title, *_), v in zip(GUIDANCE_METRICS, values):
                    csv_rows.append(["swap", w, item.set_id, item.kind, title, "lambda", v])
            lines += ["", "跨網路配對本身的代價（對照減它的純格位，三組的平均）：" + "；".join(
                f"{BACKBONE_TEXT[backbone]} " + "、".join(f"{title} {num(info['penalty'][backbone][title], '+' + spec)}"
                                                        for title, _, spec in GUIDANCE_METRICS)
                for backbone in guidance.BACKBONES) + "。"]
            for backbone in guidance.BACKBONES:
                for title, *_ in GUIDANCE_METRICS:
                    csv_rows.append(["penalty", w, backbone, "control", title, "set_minus_pure", info["penalty"][backbone][title]])
            csv_rows.append(["verdict", w, "", "", "ln FD", "valid", info["valid"]])
            csv_rows.append(["verdict", w, "", "", "ln FD", "attribution", info["verdict"]])
        if summary["equivalents"]:
            lines += ["", "## DiT 的格位相當於 U-Net 的哪個 w", "",
                      "由既有的 DDIM-50 格位內插（U-Net 的曲線在極值之後的那一段）；倍率是 (等效 w − 1) ÷ (w − 1)。超出 U-Net 曲線範圍的記「—」。",
                      "", "| 指標 | DiT 的 w | 等效的 U-Net w | 倍率 |", "|---|---|---|---|"]
            for row in summary["equivalents"]:
                lines.append(f"| {row['metric']} | {row['w']:g} | {num(row['equivalent_w'], '.2f')} | {num(row['multiplier'], '.2f')} |")
                csv_rows.append(["equivalent_w", row["w"], "", "", row["metric"], "equivalent_w", row["equivalent_w"]])
    # Phase 18 加在這張表上的一節（§4.10）：交換集合在引導軸上的位置。沒有補記的紀錄時是空的，這張表與 Phase 17 定案時
    # 逐位元相同；數字只進 `guidance_vector.csv`，這張表的 csv 不動，Phase 17 的 csv 因此不受 Phase 18 的紀錄影響。
    lines += swap_ruler_section()
    for name, record in branches.items():
        stats = branch_statistics(record)
        where = ("真實測試影像加噪後的點" if record["kind"] == "real"
                 else f"`{record.get('model')}` 種子 {record.get('train_seed')} 自己的取樣軌跡，{knob_text('w', record['w'])}")
        lines += ["", f"## 分支紀錄：{where}（{record['n_images']} 張）", "",
                  "每維平均。「可重現」是同骨幹、不同種子的兩個引導向量的內積除以引導向量的大小；"
                  "「骨幹之間 ÷ 種子之間」是同一種分支在 U-Net 與 DiT 之間的差，除以同骨幹不同種子之間的差（兩個骨幹的平均）。",
                  "", "| t | 引導向量大小 U-Net | DiT | DiT ÷ U-Net | 可重現 U-Net | DiT | 跨骨幹的餘弦 | 條件：骨幹之間 ÷ 種子之間 | 無條件 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for t, row in stats.items():
            power, repro = row["power"], row["reproducible"]
            ratio = power["dit"] / power["unet"] if power["unet"] else None
            fraction = {b: (repro[b] / power[b] if repro[b] is not None and power[b] else None) for b in guidance.BACKBONES}
            relative = {}
            for branch in guidance.BRANCHES:
                within = [row["within"][(b, branch)] for b in guidance.BACKBONES if row["within"][(b, branch)]]
                relative[branch] = row["between"][branch] / (sum(within) / len(within)) if within and row["between"][branch] is not None else None
            lines.append(f"| {t} | {num(power['unet'], '.3e')} | {num(power['dit'], '.3e')} | {num(ratio, '.2f')} | "
                         f"{num(fraction['unet'], '.2f')} | {num(fraction['dit'], '.2f')} | {num(row['agreement'], '.2f')} | "
                         f"{num(relative['cond'], '.2f')} | {num(relative['uncond'], '.2f')} |")
            for key, value in (("power_unet", power["unet"]), ("power_dit", power["dit"]), ("reproducible_unet", fraction["unet"]),
                               ("reproducible_dit", fraction["dit"]), ("agreement", row["agreement"]),
                               ("cond_between_over_within", relative["cond"]), ("uncond_between_over_within", relative["uncond"])):
                csv_rows.append(["branches", record.get("w"), name, record["kind"], f"t={t}", key, value])
            for (backbone, branch), value in row["error"].items():
                csv_rows.append(["branches", record.get("w"), name, record["kind"], f"t={t}", f"error_{backbone}_{branch}", value])
    md_path = TABLES_DIR / "dit_guidance.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(TABLES_DIR / "dit_guidance.csv", ["section", "w", "name", "kind", "metric", "quantity", "value"], csv_rows)
    return md_path, csv_path


def make_f14(cells: list[dict]) -> dict | None:
    """F14：分支紀錄（真實影像加噪後的點）對 t，與每一組交換的 λ。"""
    if not is_primary_directory():
        return None
    real = guidance_records("branches").get("real")
    summary = guidance_summary(cells)
    if real is None and summary is None:
        return None
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    colours = {"unet": "#1f77b4", "dit": "#ff7f0e"}
    if real is not None:
        stats = branch_statistics(real)
        ts = list(stats)
        for backbone in guidance.BACKBONES:
            power = [stats[t]["power"][backbone] for t in ts]
            repro = [stats[t]["reproducible"][backbone] for t in ts]
            axes[0].plot(ts, power, marker="o", color=colours[backbone], label=f"{BACKBONE_TEXT[backbone]}: within one network")
            axes[0].plot(ts, repro, marker="o", color=colours[backbone], linestyle="--", markerfacecolor="white",
                         label=f"{BACKBONE_TEXT[backbone]}: shared across seeds")
            axes[1].plot(ts, [1.0 - r / p if p else None for r, p in zip(repro, power)], marker="o", color=colours[backbone],
                         label=BACKBONE_TEXT[backbone])
        for branch, style in (("cond", "-"), ("uncond", "--")):
            relative = []
            for t in ts:
                within = [stats[t]["within"][(b, branch)] for b in guidance.BACKBONES]
                relative.append(stats[t]["between"][branch] / (sum(within) / len(within)) if all(within) else None)
            axes[2].plot(ts, relative, marker="o", linestyle=style, color="#555", label=f"{branch} branch")
        axes[0].set_yscale("log")
        axes[2].axhline(1.0, color="#999", linewidth=0.8)
    axes[0].set_title("guidance vector power (noised real images)", fontsize=10)
    axes[1].set_title("share not reproduced across seeds", fontsize=10)
    axes[2].set_title("branch distance: between backbones / between seeds", fontsize=10)
    for axis in axes[:3]:
        axis.set_xlabel("timestep t", fontsize=8)
        axis.legend(fontsize=7)
    if summary is not None:
        columns = [("control", "unet", "U | U'"), ("control", "dit", "D | D'"), ("cross", "unet", "U | D'"), ("cross", "dit", "D | U'")]
        ws = list(summary["ws"])
        for index, (kind, cond, _) in enumerate(columns):
            for offset, w in enumerate(ws):
                values = [summary["lambdas"]["ln FD"].get(s.set_id) for s in summary["sets"] if (s.kind, s.cond, s.w) == (kind, cond, w)]
                values = [v for v in values if v is not None]
                axes[3].scatter([index + 0.18 * (offset - (len(ws) - 1) / 2)] * len(values), values, s=28,
                                color=("#2ca02c", "#d62728", "#9467bd")[offset % 3], label=f"w = {w:g}" if index == 0 else "_nolegend_")
        for level in (0.0, 1.0):
            axes[3].axhline(level, color="#555", linewidth=0.9)
        for level in (1 / 3, 2 / 3):
            axes[3].axhline(level, color="#999", linewidth=0.8, linestyle=":")
        axes[3].set_xticks(range(len(columns)))
        axes[3].set_xticklabels([label for *_, label in columns], fontsize=8)
        axes[3].legend(fontsize=7)
    axes[3].set_title("placement of each set (0 = U-Net, 1 = DiT), ln FD", fontsize=10)
    axes[3].set_xlabel("conditional | unconditional branch", fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "dit_guidance.png")
    return {
        "figure_id": "F14",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F14 DiT 的引導分支。前三格來自分支的內積紀錄（真實測試影像加噪後的點，橫軸是時間步）：左一是引導向量的大小，"
            "實線是同一個網路的兩個分支相減，虛線是其中跨種子可重現的部分；左二是不可重現的比例；左三是同一種分支在兩個骨幹之間的差，"
            "除以同骨幹不同種子之間的差（1 表示換骨幹不比換種子差得多）。右一是每一組分支交換落在兩個純模型之間的位置（ln FD）："
            "0 像純 U-Net、1 像純 DiT，橫軸的「U | D'」是條件分支用 U-Net、無條件分支用另一個種子的 DiT；點線是 1/3 與 2/3。"
            "交換天生偏向條件那一邊，判讀的界線與結論見 `results/tables/dit_guidance.md`。" + CAPTION_CAVEAT
        ),
    }


# --------------------------------------------------------------------------------------
# Phase 18：同階的取樣器比較、潛空間 DiT 的兩個對照、引導向量的診斷（plan.md §4.7 第 10 項、§4.10 的 Phase 18 段）
# --------------------------------------------------------------------------------------
#
# 三張表與 F15 到 F17 只在主資料集目錄產生，輸入不齊就各自跳過。判讀準則在格位與集合產生之前就寫進 plan.md。


# ---- A：網路、階數、離散化 ----

# (標籤, 模型, 取樣器, 網路, 階數, 格點)。六個設定是 網路 × 階數 × 離散化 八個角裡有的那六個：
# Flow Matching 的網路沒有跑 DDIM 自己的格點。
FACTOR_CONFIGURATIONS = (
    ("ddim", "ddpm_unet_pixel", "ddim", "ε", 1, "DDIM"),
    ("ddimmid", "ddpm_unet_pixel", "ddimmid", "ε", 2, "DDIM"),
    ("ddimflow", "ddpm_unet_pixel", "ddimflow", "ε", 1, "flow"),
    ("midflow", "ddpm_unet_pixel", "midflow", "ε", 2, "flow"),
    ("euler", "fm_unet_pixel", "euler", "Flow Matching", 1, "flow"),
    ("midpoint", "fm_unet_pixel", "midpoint", "Flow Matching", 2, "flow"),
)
# 這一期新增的三個取樣器；只有它們有格位的 NFE 點才進表。
FACTOR_NEW = ("ddimmid", "ddimflow", "midflow")
# (因素, 被減數, 減數, 逐種子配對, 說明)。配對的兩邊是同一組權重、同一批初始雜訊；網路的對比兩邊各有自己的初始雜訊。
FACTOR_CONTRASTS = (
    ("network", "euler", "ddimflow", False, "一階，flow 格點"),
    ("network", "midpoint", "midflow", False, "二階，flow 格點"),
    ("order", "ddimmid", "ddim", True, "ε 網路，DDIM 的格點"),
    ("order", "midflow", "ddimflow", True, "ε 網路，flow 格點"),
    ("order", "midpoint", "euler", True, "Flow Matching 的網路（Phase 17 的格位）"),
    ("discretisation", "ddimflow", "ddim", True, "一階：只差格點"),
    ("discretisation", "midflow", "ddimmid", True, "二階：格點與積分變數一起換"),
)
FACTOR_TEXT = {"network": "網路", "order": "階數", "discretisation": "離散化"}
# Phase 17 的那個差（Flow Matching 的中點法 − DDIM）沿兩條路徑拆成三段；每一段是上面的一個對比。
FACTOR_PATHS = (
    ("先換階數", (("order", "ddimmid", "ddim"), ("discretisation", "midflow", "ddimmid"), ("network", "midpoint", "midflow"))),
    ("先換格點", (("discretisation", "ddimflow", "ddim"), ("order", "midflow", "ddimflow"), ("network", "midpoint", "midflow"))),
)


def factor_groups(cells: list[dict], w: float) -> dict[int, dict[str, list[dict]]]:
    """w 固定時 NFE → 設定的標籤 → 依種子排序的格位；只留這一期的取樣器有格位的 NFE。"""
    groups: dict[int, dict[str, list[dict]]] = {}
    for label, model, sampler, *_ in FACTOR_CONFIGURATIONS:
        for cell in valid_cells(cells):
            nfe = dig(cell, "efficiency.nfe")
            if (cell["model"], cell["sampler"], cell["w"]) == (model, sampler, w) and nfe is not None:
                groups.setdefault(int(nfe), {}).setdefault(label, []).append(cell)
    groups = {nfe: by for nfe, by in groups.items() if any(label in by for label in FACTOR_NEW)}
    for by in groups.values():
        for group in by.values():
            group.sort(key=lambda c: c["train_seed"])
    return groups


def factor_contrast(groups: dict[int, dict[str, list[dict]]], minuend: str, subtrahend: str, paired: bool,
                    path_: str, transform) -> dict:
    """一個對比在一個指標上、它有格位的每個 NFE 點的差與門檻（§4.7 第 10 項 (a)）。

    配對的對比：逐種子的差，門檻 t · s_d / √n，s_d 在這個對比的各 NFE 點上合併；每個點另記自己的標準差，
    超過合併值兩倍的標成 `wide`（合併會低估那個點）。不配對的對比：兩組平均相減，門檻是那兩組合併的 MRD，逐點各算。
    """
    points_at = sorted(nfe for nfe, by in groups.items() if minuend in by and subtrahend in by)
    points: dict[int, dict] = {}
    if paired:
        diffs = {nfe: _paired(groups[nfe][minuend], groups[nfe][subtrahend], path_, transform) for nfe in points_at}
        diffs = {nfe: values for nfe, values in diffs.items() if values}
        s_d, dof = pooled_std(list(diffs.values()))
        n_seeds = max((len(values) for values in diffs.values()), default=0)
        threshold = contrast_threshold(s_d, n_seeds, dof, (1.0,)) if n_seeds else None
        for nfe, values in diffs.items():
            own = mean_std(values)[1]
            points[nfe] = {"difference": sum(values) / len(values), "per_seed": values, "threshold": threshold,
                           "own_std": own, "own_threshold": contrast_threshold(own, len(values), len(values) - 1, (1.0,)),
                           "wide": bool(s_d and own is not None and own > 2 * s_d)}
        return {"paired": True, "points": points, "pooled_std": s_d, "dof": dof}
    for nfe in points_at:
        first = _values(groups[nfe][minuend], path_, transform)
        second = _values(groups[nfe][subtrahend], path_, transform)
        if not first or not second:
            continue
        s, dof = pooled_std([first, second])
        n_seeds = min(len(first), len(second))
        points[nfe] = {"difference": sum(first) / len(first) - sum(second) / len(second), "per_seed": [],
                       "threshold": contrast_threshold(s, n_seeds, dof, (1.0, -1.0)), "own_std": s, "own_threshold": None,
                       "wide": False}
    return {"paired": False, "points": points, "pooled_std": None, "dof": None}


def factor_verdict(difference: float | None, threshold: float | None) -> str:
    """一個對比在主要那一點的讀法：門檻內是「分不出來」，否則照方向。任何一個數缺了就是未定。"""
    if difference is None or threshold is None:
        return "undetermined"
    if abs(difference) <= threshold:
        return "inside"
    return "above" if difference > 0 else "below"


FACTOR_VERDICT_TEXT = {"inside": "在門檻內，分不出來", "above": "高出門檻", "below": "低於負的門檻", "undetermined": "未定：格位還沒有齊"}


def factor_summary(cells: list[dict], w: float) -> dict | None:
    """一個 w 上六個設定的 mean ± std、七個對比，與主要那一點（NFE 最少）的讀法、兩條路徑的拆解、收尾的檢查。"""
    groups = factor_groups(cells, w)
    if not groups:
        return None
    primary = min(groups)
    summary: dict = {"w": w, "nfe": sorted(groups), "primary_nfe": primary, "means": {}, "contrasts": {}, "paths": [],
                     "n": {nfe: {label: len(group) for label, group in by.items()} for nfe, by in groups.items()}}
    for title, path_, transform, _ in INTEGRATOR_METRICS:
        summary["means"][title] = {
            nfe: {label: mean_std(_values(group, path_, transform)) for label, group in by.items()} for nfe, by in groups.items()}
        summary["contrasts"][title] = {
            (factor, minuend, subtrahend): factor_contrast(groups, minuend, subtrahend, paired, path_, transform)
            for factor, minuend, subtrahend, paired, _ in FACTOR_CONTRASTS}
    main = summary["contrasts"][INTEGRATOR_METRICS[0][0]]
    summary["verdicts"] = {}
    for key, contrast in main.items():
        point = contrast["points"].get(primary, {})
        summary["verdicts"][key] = factor_verdict(point.get("difference"), point.get("threshold"))
    # Phase 17 的那個差沿兩條路徑拆成三段；每一段都有數字時三段之和恰好等於整個差（平均的相減是可加的）。
    means = summary["means"][INTEGRATOR_METRICS[0][0]][primary]
    total = means["midpoint"][0] - means["ddim"][0] if "midpoint" in means and "ddim" in means else None
    for name, segments in FACTOR_PATHS:
        values = [main[key]["points"].get(primary, {}).get("difference") for key in segments]
        summary["paths"].append({"name": name, "segments": list(zip(segments, values)),
                                 "sum": sum(values) if all(v is not None for v in values) else None, "total": total})
    # 收尾的粗略檢查：NFE 最多的那一點 `ddimmid` 對 `ddim` 的配對差。低於負的門檻要先查實作；高於正的門檻照常解讀。
    check = main[("order", "ddimmid", "ddim")]["points"]
    summary["check"] = None
    if len(check) > 1:
        last = check[max(check)]
        summary["check"] = {"nfe": max(check), "difference": last["difference"], "threshold": last["threshold"],
                            "verdict": factor_verdict(last["difference"], last["threshold"])}
    return summary


def factor_summaries(cells: list[dict]) -> list[dict]:
    """`w_main` 的比較，加上 w = 1 的對照（有格位才有）。"""
    evaluation = get_profile(False).evaluation
    return [s for s in (factor_summary(cells, w) for w in (evaluation.w_main, 1.0)) if s is not None]


def write_integrator_factor_tables(cells: list[dict]) -> tuple[Path, Path] | tuple[()]:
    """`results/tables/integrator_factors.{md,csv}`（§4.10 的 Phase 18 段）：六個設定在相同 NFE 下的比較，拆成網路、階數與離散化。"""
    summaries = factor_summaries(cells) if is_primary_directory() else []
    if not summaries:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    labels = [label for label, *_ in FACTOR_CONFIGURATIONS]
    lines = [
        "# 相同 NFE 下的六個取樣設定：網路、階數、離散化（plan.md §4.7 第 10 項 (a)，Phase 18）",
        "",
        "Flow Matching 的 Euler 與 DDIM 是同一個一階更新式，差在「哪個網路」與「在哪些訊雜比上呼叫它」。Phase 17 比的三個設定因此同時差了"
        "網路、積分的階數與離散化；這張表補上 ε 網路（基準的權重）的三個取樣器，讓每個因素都有只差它一個的配對。",
        "",
        "| 設定 | 網路 | 階數 | 格點 |",
        "|---|---|---|---|",
        *[f"| `{label}` | {network} | {order} | {grid} |" for label, _, _, network, order, grid in FACTOR_CONFIGURATIONS],
        "",
        "`ddimmid` 是 DDIM 自己的變數 (x/√ᾱ, s) 裡的中點法，走 DDIM 的時間步；`ddimflow` 是 DDIM 走 Flow Matching 均勻時間格點對應的訊雜比；"
        "`midflow` 是那組格點上、以 Flow Matching 的時間為變數的中點法。二階的取樣器每步呼叫網路兩次，N 步與一階的 2N 步 NFE 相同。"
        "數字是三個訓練種子的 mean ± std。",
        "**讀這張表之前**：(1)「網路」同時包含訓練目標、路徑與訓練時看到的雜訊分布，這張表分不開這三者。"
        "(2) flow 格點取最近的整數時間步，起點是 t = T − 1 對應的 flow 時間而不是 0；Flow Matching 的網路沒有跑 DDIM 的格點，"
        "所以離散化的效果只在 ε 網路裡量，八個角缺兩個。"
        "(3) 離散化的兩個對比不是同一件事：一階的只差格點，二階的連積分變數一起換。"
        "(4) DDIM 的最後一次呼叫在 t = 0，幾乎不移動狀態；相同 NFE 下它實際少用一次呼叫。"
        "(5) 門檻都是單一比較、α = 0.05 的，沒有對比較的次數做校正。",
        "**門檻**：階數與離散化的兩邊是同一組權重、同一批初始雜訊，用逐種子的配對差，門檻 t(0.975) × s_d ÷ √n，s_d 在那個對比的各 NFE 點上合併；"
        "表上另列主要那一點自己的標準差，超過合併值兩倍的加註。網路的兩邊各有自己的初始雜訊，用那兩組合併的 MRD。",
    ]
    csv_rows: list[list] = []
    for summary in summaries:
        w, primary = summary["w"], summary["primary_nfe"]
        lines += ["", f"## {knob_text('w', w)}", "", f"主要的點是 NFE {primary}（最少的那一點）上的 TSTR；其餘的點與指標是描述性的。", ""]
        for factor, minuend, subtrahend, _, note in FACTOR_CONTRASTS:
            verdict = summary["verdicts"][(factor, minuend, subtrahend)]
            point = summary["contrasts"][INTEGRATOR_METRICS[0][0]][(factor, minuend, subtrahend)]["points"].get(primary)
            if point is None:
                continue
            own = ("" if point["own_threshold"] is None else
                   f"這一點自己的配對差標準差 {num(point['own_std'], '.2f')}，只用它算的門檻是 {num(point['own_threshold'], '.2f')}。")
            lines.append(
                f"- {FACTOR_TEXT[factor]}（{note}）：`{minuend}` − `{subtrahend}` = {num(point['difference'], '+.2f')} pp，"
                f"門檻 {num(point['threshold'], '.2f')}：**{FACTOR_VERDICT_TEXT[verdict]}**。" + own
                + ("它超過合併值的兩倍，合併的門檻在這裡偏小。" if point["wide"] else "")
            )
        for path_info in summary["paths"]:
            if path_info["sum"] is None or path_info["total"] is None:
                continue
            parts = "，".join(f"{FACTOR_TEXT[factor]} {num(value, '+.2f')}" for (factor, _, _), value in path_info["segments"])
            lines.append(f"- `midpoint` − `ddim` = {num(path_info['total'], '+.2f')} pp，{path_info['name']}：{parts}（和 {num(path_info['sum'], '+.2f')}）。")
        if summary["check"] is not None:
            check = summary["check"]
            reading = {"inside": "在門檻內", "above": "高於門檻，照常解讀（DDIM 在這個步數還沒有收斂）",
                       "below": "**低於負的門檻，先查實作再解讀**", "undetermined": "未定"}[check["verdict"]]
            lines.append(f"- 收尾的檢查（NFE {check['nfe']} 上 `ddimmid` − `ddim` = {num(check['difference'], '+.2f')} pp，門檻 {num(check['threshold'], '.2f')}）：{reading}。"
                         "這個檢查看不到隨步長縮小的缺陷；那一類由跑格位之前的實作檢核把關（plan.md §4.9 Phase 18）。")
        lines.append("")
        for title, _, _, spec in INTEGRATOR_METRICS:
            means = summary["means"][title]
            present = [label for label in labels if any(label in by for by in means.values())]
            lines += [f"### {title}", "", "| NFE | " + " | ".join(f"`{label}`" for label in present) + " |", "|---|" + "---|" * len(present)]
            for nfe in summary["nfe"]:
                lines.append(f"| {nfe} | " + " | ".join(format_pm(*means[nfe][label], spec) if label in means[nfe] else "—" for label in present) + " |")
                for label in present:
                    if label in means[nfe]:
                        csv_rows.append([w, nfe, title, "configuration", label, "", summary["n"][nfe][label], *means[nfe][label], None, None, None])
            lines += ["", "| 因素 | 對比 | " + " | ".join(f"NFE {nfe}" for nfe in summary["nfe"]) + " | 門檻 |", "|---|---|" + "---|" * (len(summary["nfe"]) + 1)]
            for factor, minuend, subtrahend, paired, note in FACTOR_CONTRASTS:
                contrast = summary["contrasts"][title][(factor, minuend, subtrahend)]
                if not contrast["points"]:
                    continue
                row = [FACTOR_TEXT[factor], f"`{minuend}` − `{subtrahend}`（{note}）"]
                for nfe in summary["nfe"]:
                    point = contrast["points"].get(nfe)
                    if point is None:
                        row.append("—")
                        continue
                    text = num(point["difference"], "+" + spec)
                    if paired:
                        text += "（" + "、".join(format(v, "+" + spec) for v in point["per_seed"]) + "）"
                    else:
                        text += f"（MRD {num(point['threshold'], spec)}）"
                    row.append(text)
                    csv_rows.append([w, nfe, title, factor, minuend, subtrahend, len(point["per_seed"]) or None, point["difference"],
                                     point["own_std"], point["threshold"], contrast["pooled_std"], contrast["dof"]])
                first = next(iter(contrast["points"].values()))
                row.append(f"{num(first['threshold'], spec)}（配對，自由度 {contrast['dof']}）" if paired else "逐點的 MRD")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")
    md_path = TABLES_DIR / "integrator_factors.md"
    md_path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "integrator_factors.csv",
        ["w", "nfe", "metric", "kind", "label", "minus", "n_seeds", "value", "std", "threshold", "pooled_std", "dof"],
        csv_rows,
    )
    return md_path, csv_path


def make_f15(cells: list[dict]) -> dict | None:
    """F15：六個設定對 NFE（對數橫軸）。顏色是網路，線型是格點，實心與空心是階數；w = 1 的對照是較小的點。"""
    if not is_primary_directory():
        return None
    evaluation = get_profile(False).evaluation
    main, control = factor_groups(cells, evaluation.w_main), factor_groups(cells, 1.0)
    if not main:
        return None
    panels = [("TSTR", "tstr.accuracy", False), ("FD", "features.fd", True), ("coverage", "features.prdc.coverage", False)]
    colours = {"ε": "#1f77b4", "Flow Matching": "#2ca02c"}
    english = {"ε": "eps network", "Flow Matching": "flow-matching network"}
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for axis, (title, path_, logy) in zip(axes, panels):
        for label, _, _, network, order, grid in FACTOR_CONFIGURATIONS:
            style = dict(color=colours[network], linestyle="-" if grid == "flow" else "--",
                         marker="s" if order == 2 else "o", markerfacecolor=colours[network] if order == 2 else "white")
            curve = [(nfe, *seed_mean(by[label], path_)) for nfe, by in sorted(main.items()) if label in by]
            if curve:
                axis.errorbar([nfe for nfe, _, _ in curve], [mean for _, mean, _ in curve],
                              yerr=[std or 0.0 for _, _, std in curve], linewidth=1.3, capsize=3, markersize=6,
                              label=f"{label}: {english[network]}, order {order}, {'flow' if grid == 'flow' else 'DDIM'} grid", **style)
            points = [(nfe, *seed_mean(by[label], path_)) for nfe, by in sorted(control.items()) if label in by]
            if points:
                axis.errorbar([nfe for nfe, _, _ in points], [mean for _, mean, _ in points],
                              yerr=[std or 0.0 for _, _, std in points], capsize=2, markersize=4,
                              **{**style, "linestyle": "none"}, alpha=0.7)
        axis.set_xscale("log")
        if logy:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("network calls per image (NFE)", fontsize=8)
        axis.grid(alpha=0.3, which="both")
        axis.tick_params(labelsize=8)
    axes[0].legend(fontsize=6.5)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "integrator_factors.png")
    return {
        "figure_id": "F15",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            f"F15 相同 NFE 下的六個取樣設定（{knob_text('w', evaluation.w_main)}；較小的點是 w = 1 的對照，NFE 是有引導時的一半）。"
            "藍色是 ε 網路（基準的權重），綠色是 Flow Matching 的網路；實線是 Flow Matching 的訊雜比格點，虛線是 DDIM 自己的格點；"
            "空心圓是一階、實心方塊是二階。點是三個訓練種子的平均、誤差棒是標準差。"
            "同色同線型的兩條線只差積分的階數，同色同階的只差離散化，兩條實線裡階數相同的只差網路；"
            "「網路」含著目標、路徑與訓練時的雜訊分布。判讀見 `results/tables/integrator_factors.md`。"
            + CAPTION_CAVEAT
        ),
    }


# ---- B：潛空間 DiT 的兩個對照（預算探針、patch 2） ----

# 預算探針：(原配方, 續訓的變體, 表上的名字)。兩個都是 ε 目標、潛空間，種子 0。
PROBE_PAIRS = (
    ("ddpm_unet_latent", "ddpm_unet_latent_b8", "潛空間 U-Net"),
    ("ddpm_dit_latent", "ddpm_dit_latent_b8", "潛空間 DiT（patch 1）"),
)
# patch 的對照：潛空間 U-Net、Phase 17 的 patch 1、這一期的 patch 2，都在 DDIM-50。
PATCH_MODELS = (("unet", "ddpm_unet_latent", "潛空間 U-Net"), ("p1", "ddpm_dit_latent", "潛空間 DiT，patch 1"),
                ("p2", "ddpm_dit_latent_p2", "潛空間 DiT，patch 2"))
# 指標往哪個方向算「變好」：TSTR 與 coverage 越高越好，ln FD 越低越好。
METRIC_BETTER = {"TSTR (pp)": 1.0, "ln FD": -1.0, "coverage": 1.0}
PROBE_VERDICT_TEXT = {"inside": "沒有分辨出變化", "better": "仍在進步", "worse": "變差", "undetermined": "未定：格位還沒有齊"}
PATCH_OUTCOME_TEXT = {
    "no_advantage": "patch 1 對潛空間 U-Net 沒有超過 MRD 的優勢，這個 w 上沒有要解釋的東西",
    "holds": "計算量相近時仍然成立：patch 2 高於潛空間 U-Net 超過 MRD，而且與 patch 1 的差在 MRD 內",
    "gone": "優勢隨 patch 2 消失：patch 2 與潛空間 U-Net 的差在 MRD 內，而 patch 1 高於 patch 2 超過 MRD（計算量或 token 的粗細）",
    "partly": "部分：patch 2 高於潛空間 U-Net 超過 MRD，但 patch 1 又高於 patch 2 超過 MRD",
    "other": "不屬於上面任何一種，照數字報告",
    "undetermined": "未定：格位還沒有齊",
}


def is_budget_probe(model: str) -> bool:
    """這個模型名是不是「接著另一個網路訓練得更久」的變體（先導的與主資料集目錄的預算探針）。"""
    variant = ALL_VARIANTS.get(model)
    return variant is not None and variant.resume_from is not None


def ddim50_group(cells: list[dict], model: str, w: float) -> list[dict]:
    """一個潛空間配方在 DDIM-50、這個 w 上的有效格位，依種子排序。"""
    group = [c for c in valid_cells(cells) if (c["model"], c["sampler"], c["steps"], c["w"]) == (model, "ddim", PILOT_STEPS, w)]
    return sorted(group, key=lambda c: c["train_seed"])


def probe_verdict(change: float | None, threshold: float | None, better: float) -> str:
    """續訓後的變化對門檻：門檻內是沒有分辨出變化，否則依指標的方向說仍在進步或變差。"""
    if change is None or threshold is None:
        return "undetermined"
    if abs(change) <= threshold:
        return "inside"
    return "better" if change * better > 0 else "worse"


def budget_probe_summary(cells: list[dict], w: float) -> dict | None:
    """一個 w 上的預算探針（§4.7 第 10 項 (b)）：每個網路續訓後減續訓前（同一個種子），以及兩者之差的變化。

    雜訊的尺度借用兩個原配方三種子的合併標準差（單一種子沒有自己的離散；這是假設）。單一格位相減的門檻是 t · s · √2，
    兩個相減再相減是 t · s · 2。
    """
    groups = {base: ddim50_group(cells, base, w) for base, _, _ in PROBE_PAIRS}
    probes = {probe: ddim50_group(cells, probe, w) for _, probe, _ in PROBE_PAIRS}
    if not any(probes.values()):
        return None
    summary: dict = {"w": w, "metrics": {}}
    for title, path_, transform, _ in INTEGRATOR_METRICS:
        s, dof = pooled_std([_values(group, path_, transform) for group in groups.values()])
        t = t_critical(dof) if dof else None
        single = None if s is None or t is None else t * s * 2.0 ** 0.5
        double = None if s is None or t is None else t * s * 2.0
        rows, changes = [], {}
        for base, probe, label in PROBE_PAIRS:
            seed = probes[probe][0]["train_seed"] if probes[probe] else None
            before = next((transform(dig(c, path_)) for c in groups[base] if c["train_seed"] == seed and dig(c, path_) is not None), None)
            after = transform(dig(probes[probe][0], path_)) if probes[probe] and dig(probes[probe][0], path_) is not None else None
            change = after - before if before is not None and after is not None else None
            changes[base] = change
            rows.append({"base": base, "probe": probe, "label": label, "seed": seed, "before": before, "after": after, "change": change,
                         "threshold": single, "verdict": probe_verdict(change, single, METRIC_BETTER[title]),
                         "group": mean_std(_values(groups[base], path_, transform))})
        unet, dit = changes[PROBE_PAIRS[0][0]], changes[PROBE_PAIRS[1][0]]
        gap = dit - unet if unet is not None and dit is not None else None
        summary["metrics"][title] = {
            "rows": rows, "pooled_std": s, "dof": dof, "gap_change": gap, "gap_threshold": double,
            "gap_verdict": "undetermined" if gap is None or double is None else ("inside" if abs(gap) <= double else "moved"),
        }
    return summary


def patch_outcome(advantage: float | None, mrd_advantage: float | None, p2_minus_unet: float | None, mrd_p2: float | None,
                  p1_minus_p2: float | None, mrd_patch: float | None) -> str:
    """§4.7 第 10 項 (b) 的 patch 判讀。先看 patch 1 有沒有優勢；有的話由兩個差一起決定。"""
    if advantage is None or mrd_advantage is None:
        return "undetermined"
    if advantage <= mrd_advantage:
        return "no_advantage"
    if None in (p2_minus_unet, mrd_p2, p1_minus_p2, mrd_patch):
        return "undetermined"
    keeps = p2_minus_unet > mrd_p2
    drops = p1_minus_p2 > mrd_patch
    if keeps and abs(p1_minus_p2) <= mrd_patch:
        return "holds"
    if abs(p2_minus_unet) <= mrd_p2 and drops:
        return "gone"
    if keeps and drops:
        return "partly"
    return "other"


def _mrd_between(first: list[float], second: list[float]) -> tuple[float | None, float | None]:
    """兩組的平均之差與那兩組合併的 MRD。"""
    if not first or not second:
        return None, None
    s, dof = pooled_std([first, second])
    return sum(first) / len(first) - sum(second) / len(second), contrast_threshold(s, min(len(first), len(second)), dof, (1.0, -1.0))


def patch_summary(cells: list[dict], w: float) -> dict | None:
    """一個 w 上三個潛空間配方的比較，以及把 patch 2 放進 CD 那個角重算的骨幹 × 空間交互作用。"""
    groups = {key: ddim50_group(cells, model, w) for key, model, _ in PATCH_MODELS}
    if not groups["p2"]:
        return None
    summary: dict = {"w": w, "n": {key: len(group) for key, group in groups.items()}, "metrics": {}}
    pixel = {"unet": ddim50_group(cells, "ddpm_unet_pixel", w), "dit": ddim50_group(cells, "ddpm_dit_pixel", w)}
    for title, path_, transform, _ in INTEGRATOR_METRICS:
        values = {key: _values(group, path_, transform) for key, group in groups.items()}
        advantage, mrd_advantage = _mrd_between(values["p1"], values["unet"])
        p2_minus_unet, mrd_p2 = _mrd_between(values["p2"], values["unet"])
        p1_minus_p2, mrd_patch = _mrd_between(values["p1"], values["p2"])
        interactions = {}
        corner = {"base": _values(pixel["unet"], path_, transform), "D": _values(pixel["dit"], path_, transform), "C": values["unet"]}
        for key in ("p1", "p2"):
            four = [values[key], corner["C"], corner["D"], corner["base"]]
            if all(four):
                s, dof = pooled_std(four)
                means = [sum(v) / len(v) for v in four]
                interactions[key] = (means[0] - means[1] - means[2] + means[3],
                                     contrast_threshold(s, min(len(v) for v in four), dof, (1.0, -1.0, -1.0, 1.0)))
        summary["metrics"][title] = {
            "means": {key: mean_std(v) for key, v in values.items()},
            "advantage": advantage, "mrd_advantage": mrd_advantage, "p2_minus_unet": p2_minus_unet, "mrd_p2": mrd_p2,
            "p1_minus_p2": p1_minus_p2, "mrd_patch": mrd_patch, "interactions": interactions,
            "outcome": patch_outcome(advantage, mrd_advantage, p2_minus_unet, mrd_p2, p1_minus_p2, mrd_patch),
        }
    return summary


def latent_efficiency(cells: list[dict]) -> list[dict]:
    """每個配方的參數量與單次前向的 GFLOPs（各取第一個種子的格位），與它對同空間 U-Net 的比。"""
    def first(model: str) -> dict | None:
        group = [c for c in valid_cells(cells) if c["model"] == model and dig(c, "efficiency.gflops_forward")]
        return min(group, key=lambda c: (c["train_seed"], c["cell_id"])) if group else None

    rows = []
    for label, model, reference in (
        ("像素 U-Net", "ddpm_unet_pixel", "ddpm_unet_pixel"), ("像素 DiT", "ddpm_dit_pixel", "ddpm_unet_pixel"),
        ("潛空間 U-Net", "ddpm_unet_latent", "ddpm_unet_latent"), ("潛空間 DiT，patch 1", "ddpm_dit_latent", "ddpm_unet_latent"),
        ("潛空間 DiT，patch 2", "ddpm_dit_latent_p2", "ddpm_unet_latent"),
    ):
        cell, base = first(model), first(reference)
        if cell is None or base is None:
            continue
        rows.append({"label": label, "model": model, "params": dig(cell, "efficiency.params"),
                     "gflops": dig(cell, "efficiency.gflops_forward"),
                     "ratio": dig(cell, "efficiency.gflops_forward") / dig(base, "efficiency.gflops_forward")})
    return rows


def write_latent_dit_control_tables(cells: list[dict]) -> tuple[Path, Path] | tuple[()]:
    """`results/tables/latent_dit_controls.{md,csv}`（§4.10 的 Phase 18 段）：預算探針與 patch 2。"""
    if not is_primary_directory():
        return ()
    evaluation = get_profile(False).evaluation
    primary_ws = (1.0, evaluation.w_main)
    probes = [s for s in (budget_probe_summary(cells, w) for w in primary_ws) if s is not None]
    patches = {w: s for w, s in ((w, patch_summary(cells, w)) for w in evaluation.w_grid) if s is not None}
    if not probes and not patches:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 潛空間 DiT 的兩個對照：預算探針與 patch 2（plan.md §4.7 第 10 項 (b)，Phase 18）",
        "",
        "Phase 17 的組合表裡，DiT 在潛空間相對於 U-Net 的表現與在像素空間不同，但那個比較帶著兩個但書：潛空間 DiT 用 patch 1，"
        "每次前向的計算量是潛空間 U-Net 的好幾倍；而且它在那個預算下有沒有收斂沒有量過。這張表各用一個對照去碰這兩件事。"
        "所有格位都在 DDIM-50。",
    ]
    csv_rows: list[list] = []
    if probes:
        lines += [
            "", "## 預算探針：種子 0，由 192 續訓到 384 個 epoch", "",
            "兩個網路都從自己跑完之後的續跑點接著訓練，所以是同一條訓練軌跡走得更久。「變化」是續訓後的格位減續訓前同一個種子的格位。",
            "**讀這一節之前**：(1) 只有一個種子，沒有自己的離散；門檻借用兩個原配方三個種子的合併標準差當雜訊的尺度，這是假設。"
            "(2) 單一格位相減的門檻是 t(0.975) × s × √2，兩個變化再相減是 t × s × 2，只分得出比它大的變化。"
            "(3) 在門檻內不等於已經收斂，只表示這個探針分辨不出來。主要的指標是 TSTR；ln FD 與 coverage 並列。",
        ]
        for summary in probes:
            w = summary["w"]
            lines += ["", f"### {knob_text('w', w)}", ""]
            main = summary["metrics"][INTEGRATOR_METRICS[0][0]]
            for row in main["rows"]:
                if row["change"] is None:
                    continue
                lines.append(f"- {row['label']}：TSTR 變化 {num(row['change'], '+.2f')} pp，門檻 {num(row['threshold'], '.2f')}："
                             f"**{PROBE_VERDICT_TEXT[row['verdict']]}**。")
            if main["gap_change"] is not None:
                reading = {"inside": "**沒有分辨出變化**", "moved": "**超過門檻**", "undetermined": "未定"}[main["gap_verdict"]]
                lines.append(f"- DiT 減 U-Net 的差：變化 {num(main['gap_change'], '+.2f')} pp，門檻 {num(main['gap_threshold'], '.2f')}：{reading}。")
            lines += ["", "| 指標 | 網路 | 續訓前（種子 0） | 續訓後 | 變化 | 門檻 | 原配方三個種子 |", "|---|---|---|---|---|---|---|"]
            for title, _, _, spec in INTEGRATOR_METRICS:
                metric = summary["metrics"][title]
                for row in metric["rows"]:
                    lines.append(f"| {title} | {row['label']} | {num(row['before'], spec)} | {num(row['after'], spec)} | "
                                 f"{num(row['change'], '+' + spec)} | {num(row['threshold'], spec)} | {format_pm(*row['group'], spec)} |")
                    csv_rows.append(["budget_probe", w, title, row["probe"], row["base"], row["seed"], row["after"], row["before"],
                                     row["change"], row["threshold"], row["verdict"]])
                lines.append(f"| {title} | DiT 減 U-Net 的差 | — | — | {num(metric['gap_change'], '+' + spec)} | {num(metric['gap_threshold'], spec)} | — |")
                csv_rows.append(["budget_probe", w, title, "gap", "", None, None, None, metric["gap_change"], metric["gap_threshold"], metric["gap_verdict"]])
    if patches:
        lines += [
            "", "## patch 2：計算量接近潛空間 U-Net 的潛空間 DiT", "",
            "`ddpm_dit_latent_p2` 與 `ddpm_dit_latent` 只差 patch 大小（2 對 1），三個種子從零訓練，預算與配方相同。",
            "**讀這一節之前**：patch 2 同時改了兩件事——每次前向的計算量，與一個 token 涵蓋的範圍——這張表分不開它們。"
            "判讀只在 patch 1 對潛空間 U-Net 有優勢（超過 MRD）的 w 上做；主要的指標是 TSTR，在 w = 1 與主值上各自看。",
            "",
        ]
        efficiency = latent_efficiency(cells)
        if efficiency:
            lines += ["| 配方 | 參數量 | 單次前向 GFLOPs | 對同空間 U-Net 的比 |", "|---|---|---|---|"]
            for row in efficiency:
                lines.append(f"| {row['label']} | {row['params']:,} | {num(row['gflops'], '.4f')} | {num(row['ratio'], '.2f')} |")
                csv_rows.append(["efficiency", None, "gflops_forward", row["model"], "", None, row["gflops"], row["params"], row["ratio"], None, ""])
            lines.append("")
        title0 = INTEGRATOR_METRICS[0][0]
        for w in primary_ws:
            if w not in patches:
                continue
            metric = patches[w]["metrics"][title0]
            lines.append(f"- {knob_text('w', w)}：**{PATCH_OUTCOME_TEXT[metric['outcome']]}**。"
                         f"patch 1 − U-Net {num(metric['advantage'], '+.2f')} pp（MRD {num(metric['mrd_advantage'], '.2f')}），"
                         f"patch 2 − U-Net {num(metric['p2_minus_unet'], '+.2f')}（{num(metric['mrd_p2'], '.2f')}），"
                         f"patch 1 − patch 2 {num(metric['p1_minus_p2'], '+.2f')}（{num(metric['mrd_patch'], '.2f')}）。")
            for key, name in (("p1", "patch 1"), ("p2", "patch 2")):
                if key in metric["interactions"]:
                    value, threshold = metric["interactions"][key]
                    lines.append(f"  - 骨幹 × 空間的交互作用，潛空間 DiT 用 {name}：{num(value, '+.2f')} pp（門檻 {num(threshold, '.2f')}）。")
        lines += ["", "### 整條 w 曲線", ""]
        for title, _, _, spec in INTEGRATOR_METRICS:
            lines += [f"**{title}**", "", "| w | " + " | ".join(label for _, _, label in PATCH_MODELS) + " | patch 2 − U-Net | patch 1 − patch 2 |",
                      "|---|" + "---|" * (len(PATCH_MODELS) + 2)]
            for w, summary in patches.items():
                metric = summary["metrics"][title]
                cells_text = [format_pm(*metric["means"][key], spec) if metric["means"][key][0] is not None else "—" for key, _, _ in PATCH_MODELS]
                lines.append(f"| {w:g} | " + " | ".join(cells_text) + f" | {num(metric['p2_minus_unet'], '+' + spec)} | {num(metric['p1_minus_p2'], '+' + spec)} |")
                for key, model, _ in PATCH_MODELS:
                    mean, std = metric["means"][key]
                    if mean is not None:
                        csv_rows.append(["patch", w, title, model, "", summary["n"][key], mean, std, None, None, ""])
                csv_rows.append(["patch", w, title, "p2_minus_unet", "", None, metric["p2_minus_unet"], None, None, metric["mrd_p2"], ""])
                csv_rows.append(["patch", w, title, "p1_minus_p2", "", None, metric["p1_minus_p2"], None, None, metric["mrd_patch"], ""])
                csv_rows.append(["patch", w, title, "outcome", "", None, metric["advantage"], None, None, metric["mrd_advantage"], metric["outcome"]])
            lines.append("")
    md_path = TABLES_DIR / "latent_dit_controls.md"
    md_path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    csv_path = write_csv_table(
        TABLES_DIR / "latent_dit_controls.csv",
        ["section", "w", "metric", "label", "base", "seed", "value", "reference", "change", "threshold", "verdict"],
        csv_rows,
    )
    return md_path, csv_path


def make_f16(cells: list[dict]) -> dict | None:
    """F16：左邊是預算探針（TSTR 對 epoch 數，兩個 w），右邊兩格是三個潛空間配方的 w 曲線（TSTR 與 FD）。"""
    if not is_primary_directory():
        return None
    evaluation = get_profile(False).evaluation
    patches = {w: s for w, s in ((w, patch_summary(cells, w)) for w in evaluation.w_grid) if s is not None}
    probes = [s for s in (budget_probe_summary(cells, w) for w in (1.0, evaluation.w_main)) if s is not None]
    if not patches and not probes:
        return None
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colours = {"ddpm_unet_latent": MODEL_STYLE["ddpm_unet_latent"][0], "ddpm_dit_latent": MODEL_STYLE["ddpm_dit_latent"][0],
               "ddpm_dit_latent_p2": MODEL_STYLE["ddpm_dit_latent_p2"][0]}
    english = {"ddpm_unet_latent": "latent U-Net", "ddpm_dit_latent": "latent DiT, patch 1", "ddpm_dit_latent_p2": "latent DiT, patch 2"}
    # 預算探針：橫軸是 epoch 數；續訓前的點帶著原配方三個種子的標準差當誤差棒
    for summary in probes:
        for row in summary["metrics"]["TSTR (pp)"]["rows"]:
            if row["before"] is None or row["after"] is None:
                continue
            style = "-" if summary["w"] != 1.0 else "--"
            axes[0].errorbar([192, 384], [row["before"], row["after"]], yerr=[row["group"][1] or 0.0, 0.0], marker="o", capsize=3,
                             color=colours[row["base"]], linestyle=style, linewidth=1.4,
                             label=f"{english[row['base']]}, w = {summary['w']:g}")
    axes[0].set_xticks([192, 384])
    axes[0].set_xlabel("training epochs (seed 0)", fontsize=8)
    axes[0].set_title("budget probe: TSTR (pp)", fontsize=10)
    for axis, (title, metric_title, logy) in zip(axes[1:], (("TSTR (pp)", "TSTR (pp)", False), ("FD", "ln FD", True))):
        for key, model, _ in PATCH_MODELS:
            curve = [(w, *summary["metrics"][metric_title]["means"][key]) for w, summary in patches.items()
                     if summary["metrics"][metric_title]["means"][key][0] is not None]
            if not curve:
                continue
            means = [math.exp(m) if logy else m for _, m, _ in curve]
            # ln FD 的標準差換回 FD 的相對誤差
            errors = [(math.exp(m) * (s or 0.0)) if logy else (s or 0.0) for _, m, s in curve]
            axis.errorbar([w for w, _, _ in curve], means, yerr=errors, marker=MODEL_STYLE[model][1], color=colours[model],
                          linewidth=1.4, capsize=3, label=english[model])
        if logy:
            axis.set_yscale("log")
        axis.set_xlabel("guidance weight w (DDIM-50)", fontsize=8)
        axis.set_title(title, fontsize=10)
    for axis in axes:
        axis.grid(alpha=0.3, which="both")
        axis.tick_params(labelsize=8)
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "latent_dit_controls.png")
    return {
        "figure_id": "F16",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F16 潛空間 DiT 的兩個對照。左：預算探針，種子 0 的兩個網路由 192 續訓到 384 個 epoch 前後的 TSTR"
            f"（實線 {knob_text('w', evaluation.w_main)}，虛線 w = 1；192 那一點的誤差棒是原配方三個種子的標準差，續訓後只有一個種子）。"
            "中與右：潛空間 U-Net、潛空間 DiT 的 patch 1 與 patch 2 在 DDIM-50 上的 w 曲線，三個訓練種子的 mean ± std。"
            "patch 2 的單次前向計算量接近潛空間 U-Net，patch 1 是它的好幾倍；patch 大小同時改了計算量與 token 的粗細。"
            "判讀見 `results/tables/latent_dit_controls.md`。"
            + CAPTION_CAVEAT
        ),
    }


# ---- C：引導向量（plan.md §4.7 第 10 項 (c)） ----

# 判讀的規則與界線在 `eval/guidance_vector.py`；這裡只把結局翻成一句話。
TRANSPLANT_ATTRIBUTION_TEXT = {
    "guidance_vector": "被推動的距離隨引導向量走",
    "conditional": "被推動的距離隨條件預測走",
    "between": "介於兩者或離軸，照數字報告",
    "undetermined": "未定：跨骨幹的集合還沒有齊",
    "invalid": "不判讀：有跨骨幹的集合含非有限值（valid = false）",
}
WINDOW_OUTCOME_TEXT = {
    "high_noise": "高雜訊那一段就夠",
    "low_noise": "低雜訊那一段就夠",
    "either": "任一段都夠",
    "both": "兩段都要",
    "inseparable": "分不開",
    "undetermined": "未定：時間窗的集合還沒有齊",
    "invalid": "不判讀：有時間窗的集合含非有限值（valid = false）",
}
WINDOW_TEXT = {"first": "前半（高雜訊）", "last": "後半（低雜訊）"}
BACKBONE_SHORT = {"unet": "U", "dit": "D"}
VECTOR_KIND_TEXT = {"control": "對照", "cross": "跨骨幹"}
SWEEP_BAND_TEXT = {"mean": "整張平均", "coarse": "粗", "medium": "中", "fine": "細"}
# 像素統計的三欄（`guidance_vector.pixel_statistics`）
PIXEL_COLUMNS = (("brightness_dispersion", "亮度的離散"), ("contrast", "對比"), ("neighbour_rms", "相鄰像素差"))
# 一組移植或時間窗並列的格位指標：(欄名, 取值, 顯示格式)。紀錄的欄位與格位 JSON 相同。
VECTOR_SET_METRICS = (
    ("FD（對真實資料）", lambda r: r["features"]["fd"], ".2f"),
    ("coverage", lambda r: r["features"]["prdc"]["coverage"], ".3f"),
    ("TSTR (pp)", lambda r: 100.0 * r["tstr"]["accuracy"], ".2f"),
    ("TRTS (pp)", lambda r: 100.0 * r["trts"]["accuracy"], ".2f"),
)


def vector_records(kind: str) -> dict[str, dict]:
    """`results/phase18/guidance_vector/{distances,sets,sweeps}/` 的紀錄，鍵是檔名（不含副檔名）。"""
    directory = GUIDANCE_VECTOR_DIR / kind
    return {path.stem: read_json(path) for path in sorted(directory.glob("*.json"))} if directory.exists() else {}


def unsigned_zero(value: float | None, spec: str) -> str:
    """`num`，但不寫出「-0.000」：正好落在軸上的集合，離軸量是捨入誤差大小的正數或負數。"""
    text = num(value, spec)
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def _average(values: list) -> float | None:
    """有值的那幾個的平均；一個都沒有是 None。"""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def vector_summary() -> dict | None:
    """C 的全部判讀：量尺的基準與前提、兩個純模型的引導軸、交換集合在軸上的位置、移植的 φ 與歸因、時間窗的 ψ 與結局。

    一切由 `distances/stored.json` 出發：兩個純模型被推動的距離是 φ 與 ψ 的單位，沒有它就沒有判讀。
    """
    distances = vector_records("distances")
    stored = distances.get("stored")
    if stored is None:
        return None
    evaluation = get_profile(False).evaluation
    w_main = float(evaluation.w_main)
    names = set(stored["sets"])

    def fd(first: str, second: str) -> float:
        return gvec.fd_between(stored, first, second)

    def root(first: str, second: str) -> float | None:
        return gvec.distance(fd(first, second)) if {first, second} <= names else None

    reference = gvec.displacement_reference(gvec.pure_displacements(stored, w_main))

    # 兩個純模型的引導軸：每個網路以自己 w = 1 的格位為 0、w_main 的格位為 1，其餘的 w 落在哪裡
    axes: list[dict] = []
    for backbone in guidance.BACKBONES:
        for seed in TRAIN_SEEDS:
            origin, end = guidance.pure_cell_id(backbone, seed, 1.0), guidance.pure_cell_id(backbone, seed, w_main)
            for w in evaluation.w_grid:
                cell = guidance.pure_cell_id(backbone, seed, w)
                if {origin, end, cell} <= names:
                    axes.append({"backbone": backbone, "seed": seed, "w": w, "set_id": cell,
                                 **gvec.rulers(fd(origin, cell), fd(end, cell), fd(origin, end))})
    # 量尺的地板：同一個 w 上，同骨幹兩個種子之間、與兩個骨幹之間（同一個種子序號）的距離
    floors: list[dict] = []
    for w in evaluation.w_grid:
        cells = {backbone: [guidance.pure_cell_id(backbone, seed, w) for seed in TRAIN_SEEDS] for backbone in guidance.BACKBONES}
        row: dict = {"w": w}
        for backbone, ids in cells.items():
            row[backbone] = _average([root(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]])
        row["between"] = _average([root(a, b) for a, b in zip(cells["unet"], cells["dit"])])
        floors.append(row)

    # Phase 17 的交換集合：軸是條件網路自己的（終點是它在同一個 w 的格位）
    swaps: list[dict] = []
    for item in guidance.swap_sets():
        origin = guidance.pure_cell_id(item.cond, item.cond_seed, 1.0)
        if not {item.set_id, origin, item.reference_cell} <= names:
            continue
        block = gvec.rulers(fd(origin, item.set_id), fd(item.reference_cell, item.set_id), fd(origin, item.reference_cell))
        swaps.append({"item": item, **block, "own": gvec.distance(block["fd_axis"]),
                      "to_uncond_cell": root(guidance.pure_cell_id(item.uncond, item.uncond_seed, item.w), item.set_id)})

    records = vector_records("sets")
    d_unet, d_dit = reference["d_unet"], reference["d_dit"]

    # 移植
    planned = gvec.transplant_sets(w_main)
    transplants: list[dict] = []
    for item in planned:
        record = records.get(item.set_id)
        if record is None:
            continue
        block = record["rulers"]
        score = gvec.transplant_score(block["displacement"], d_unet, d_dit, item.base) if record["valid"] else None
        transplants.append({"item": item, "record": record, **block, "score": score})
    controls = {row["item"].base: (row["score"], row["off_axis"]) for row in transplants if row["item"].kind == "control"}
    validity = gvec.transplant_validity(controls)
    cross = [(row["score"], row["off_axis"]) for row in transplants if row["item"].kind == "cross"]
    # 含非有限值的集合量不出位移：對照是這樣就不通過（`transplant_validity`），跨骨幹的是這樣就不判讀——
    # 不能寫成「還沒有齊」，那個說法等不到補齊的一天
    transplant_invalid = [row["item"].set_id for row in transplants if not row["record"]["valid"]]
    attribution = None
    if validity:
        complete = len(cross) == sum(1 for item in planned if item.kind == "cross")
        if any(row["item"].kind == "cross" and not row["record"]["valid"] for row in transplants):
            attribution = "invalid"
        else:
            attribution = gvec.transplant_attribution(cross) if complete else "undetermined"

    # 時間窗
    windows: list[dict] = []
    for item in gvec.window_sets(w_main):
        record = records.get(item.set_id)
        if record is not None:
            windows.append({"item": item, "record": record, **record["rulers"]})
    window_invalid = [row["item"].set_id for row in windows if not row["record"]["valid"]]
    by_window: dict[str, dict] = {}
    for window in gvec.WINDOWS:
        means = {}
        for backbone in guidance.BACKBONES:
            values = [row["displacement"] for row in windows
                      if (row["item"].window, row["item"].base) == (window, backbone) and row["record"]["valid"]]
            means[backbone] = sum(values) / len(values) if len(values) == len(TRAIN_SEEDS) else None
        excess = means["dit"] - means["unet"] if None not in means.values() else None
        between = None
        if "windows" in distances:
            pairs = [(a.set_id, b.set_id) for a in gvec.window_sets(w_main) for b in gvec.window_sets(w_main)
                     if (a.base, b.base, a.window, b.window) == ("unet", "dit", window, window) and a.base_seed == b.base_seed]
            listed = set(distances["windows"]["sets"])
            between = _average([gvec.distance(gvec.fd_between(distances["windows"], a, b)) for a, b in pairs if {a, b} <= listed])
        by_window[window] = {"unet": means["unet"], "dit": means["dit"], "excess": excess, "between": between,
                             "score": None if excess is None else gvec.window_score(excess, reference["gap"])}
    return {
        "w": w_main, "stored": stored, "reference": reference, "axes": axes, "floors": floors, "swaps": swaps,
        "transplants": transplants, "validity": validity, "attribution": attribution,
        "transplant_labels": not gvec.mostly_off_axis([row["off_axis"] for row in transplants]),
        "transplant_invalid": transplant_invalid,
        "windows": windows, "by_window": by_window,
        "window_invalid": window_invalid,
        "window_outcome": "invalid" if window_invalid else gvec.window_outcome(by_window["first"]["score"], by_window["last"]["score"]),
        "window_labels": not gvec.mostly_off_axis([row["off_axis"] for row in windows]),
    }


def swap_ruler_rows(summary: dict, w: float) -> list[dict]:
    return [row for row in summary["swaps"] if row["item"].w == w]


def swap_ruler_lines(summary: dict) -> list[str]:
    """Phase 17 的交換集合在引導軸上的位置：每個 w 一張表，每一組一列。`dit_guidance.md` 與 `guidance_vector.md` 共用。"""
    lines: list[str] = []
    for w in sorted({row["item"].w for row in summary["swaps"]}):
        lines += ["", f"**{knob_text('w', w)}**", "",
                  "| 集合 | 種類 | 條件分支 | 無條件分支 | 被推動的距離 | ÷ 條件網路自己的 | 軸上的位置 | 離軸量 |", "|---|---|---|---|---|---|---|---|"]
        for row in swap_ruler_rows(summary, w):
            item = row["item"]
            lines.append(f"| `{item.set_id}` | {VECTOR_KIND_TEXT[item.kind]} | {BACKBONE_TEXT[item.cond]} s{item.cond_seed} | "
                         f"{BACKBONE_TEXT[item.uncond]} s{item.uncond_seed} | {num(row['displacement'], '.2f')} | "
                         f"{num(row['displacement'] / row['own'] if row['own'] else None, '.2f')} | {num(row['position'], '.2f')} | "
                         f"{unsigned_zero(row['off_axis'], '.3f')} |")
    return lines


def swap_ruler_section() -> list[str]:
    """`dit_guidance.md` 上 Phase 18 加的那一節（§4.10 的 Phase 18 段）。沒有補記的紀錄就沒有這一節，那張表與 Phase 17 定案時逐位元相同。"""
    summary = vector_summary()
    if summary is None or not summary["swaps"]:
        return []
    return [
        "", "## 交換集合在引導軸上的位置（Phase 18 的補記，plan.md §4.7 第 10 項 (c)(i)）", "",
        "上面的 λ 把每一組放在兩個純模型之間。這一節換一把尺：兩個生成集合在 judge 特徵空間裡的 FD 是平方距離，"
        "所以距離取它的平方根。「被推動的距離」是一組到條件網路自己 w = 1 那一格的距離（兩者同一批初始雜訊）；"
        "「引導軸」由那一格（位置 0）到條件網路在同一個 w 的格位（位置 1），位置與離軸量由三個 FD 用餘弦定理算，"
        f"離軸量以軸長的平方為單位，不超過 {gvec.ON_AXIS_BOUND:g} 算在軸上。"
        "這些集合在量尺訂出來之前就存在，所以這一節是事後量的描述，上面的歸因不因它而改。"
        "移植、時間窗與類別掃描見 `guidance_vector.md`。",
        *swap_ruler_lines(summary),
    ]


def _backbone_indices(networks: list[str]) -> dict[str, list[int]]:
    return {backbone: [i for i, name in enumerate(networks) if name.startswith(backbone)] for backbone in guidance.BACKBONES}


def sweep_statistics(records: list[dict]) -> dict[int, dict]:
    """幾份類別掃描紀錄（同一組時間步）的導出量：每個骨幹對它的網路取平均，幾份紀錄再取平均。每維平均。

    每個骨幹：`guidance`、`inside`、`outside`（引導向量與它的兩份，能量相加）、`between_class`、`plane`；
    `shared[part]` 是那一份在同骨幹兩個種子之間的內積（兩個獨立訓練的網路都有的部分，能量減它是種子自己的）；
    `bands[part]` 是四個頻段的能量；`weight` 是影像自己那一類的仿射權重，只有全部影像的權重都定得出來時才有。
    `cosine` 是兩個骨幹的引導向量之間的餘弦。
    """
    out: dict[int, dict] = {}
    for t in records[0]["timesteps"]:
        rows = []
        for record in records:
            stat = record["statistics"][str(t)]
            indices = _backbone_indices(record["networks"])
            row: dict = {}
            for backbone, index in indices.items():
                entry = {name: _average([stat[name][i] for i in index]) for name in gvec.SWEEP_ENERGIES}
                entry["shared"] = {part: _average([stat["gram"][part][i][j] for i in index for j in index if i != j])
                                   for part in gvec.SWEEP_PARTS}
                entry["bands"] = {part: [_average([stat["bands"][part][i][band] for i in index]) for band in range(len(gvec.BAND_NAMES))]
                                  for part in gvec.SWEEP_PARTS}
                determined = all(stat["full_rank"][i] == 1.0 for i in index)
                entry["weight"] = _average([stat["weight_true"][i] for i in index]) if determined else None
                row[backbone] = entry
            inner = _average([stat["gram"]["guidance"][i][j] for i in indices["unet"] for j in indices["dit"]])
            scale = (row["unet"]["guidance"] or 0.0) * (row["dit"]["guidance"] or 0.0)
            row["cosine"] = inner / scale**0.5 if inner is not None and scale > 0 else None
            rows.append(row)
        merged: dict = {"cosine": _average([row["cosine"] for row in rows])}
        for backbone in guidance.BACKBONES:
            entries = [row[backbone] for row in rows]
            merged[backbone] = {
                **{name: _average([e[name] for e in entries]) for name in gvec.SWEEP_ENERGIES},
                "shared": {part: _average([e["shared"][part] for e in entries]) for part in gvec.SWEEP_PARTS},
                "bands": {part: [_average([e["bands"][part][band] for e in entries]) for band in range(len(gvec.BAND_NAMES))]
                          for part in gvec.SWEEP_PARTS},
                "weight": _average([e["weight"] for e in entries]) if all(e["weight"] is not None for e in entries) else None,
            }
        out[int(t)] = merged
    return out


def sweep_groups(sweeps: dict[str, dict]) -> list[tuple[str, str, dict[int, dict]]]:
    """類別掃描的三組狀態：(鍵, 說明, 導出量)。軌跡的紀錄依軌跡所屬的骨幹合起來——同一批狀態上六個網路都算過。"""
    groups: list[tuple[str, str, dict[int, dict]]] = []
    if "real" in sweeps:
        groups.append(("real", f"真實測試影像加噪後的點（{sweeps['real']['n_images']} 張）", sweep_statistics([sweeps["real"]])))
    for backbone, model in guidance.BACKBONES.items():
        records = [r for r in sweeps.values() if r["kind"] == "trajectory" and r.get("model") == model]
        if records:
            groups.append((f"trajectory_{backbone}",
                           f"{BACKBONE_TEXT[backbone]} 自己的取樣軌跡上的點（{len(records)} 個網路的軌跡，各 {records[0]['n_images']} 張）",
                           sweep_statistics(records)))
    return groups


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def _difference(first: float | None, second: float | None) -> float | None:
    return first - second if first is not None and second is not None else None


def write_guidance_vector_tables() -> tuple[Path, Path] | tuple[()]:
    """`results/tables/guidance_vector.{md,csv}`（§4.10 的 Phase 18 段）：量尺、交換集合的補記、移植、時間窗、類別掃描。"""
    if not is_primary_directory():
        return ()
    summary = vector_summary()
    groups = sweep_groups(vector_records("sweeps"))
    if summary is None and not groups:
        return ()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows: list[list] = []
    lines = [
        "# 引導向量：同樣的 w，DiT 的樣本為什麼被推得比較遠（plan.md §4.7 第 10 項 (c)，Phase 18）",
        "",
        "用基準（U-Net）與 DiT 各三個種子的既有權重，DDIM-50，不訓練任何網路；這些集合與紀錄不在矩陣裡，不進主表。"
        "引導後的預測是「條件預測 + (w − 1) × 引導向量」，引導向量是同一個網路的條件預測減無條件預測。"
        "這一期只定位差別在哪裡，不對任何網路的條件化做介入。",
        "**量尺**：兩個生成集合在 judge 特徵空間裡的 FD 是平方距離，所以距離取它的平方根，FD 不拿來線性地比。"
        "「被推動的距離」D 是一組到「同一個條件網路、同一批初始雜訊、w = 1」那一格的距離。"
        "「引導軸」由那一格（位置 0）到那個網路在同一個 w 的格位（位置 1）；一組在軸上的位置與離軸量由三個 FD 用餘弦定理算，"
        f"離軸量以軸長的平方為單位，不超過 {gvec.ON_AXIS_BOUND:g}（離軸的距離不到軸長的一半）算在軸上。",
    ]
    if summary is not None:
        w = summary["w"]
        reference = summary["reference"]
        holds = {True: "成立", False: "**不成立：移植與時間窗的分數沒有單位**", None: "未定"}[reference["holds"]]
        lines += [
            "", f"## 兩個純模型的引導軸（以 {knob_text('w', w)} 的格位為位置 1）", "",
            f"D_U = {num(reference['d_unet'], '.3f')}，D_D = {num(reference['d_dit'], '.3f')}（三個種子的平均），"
            f"差 {num(reference['gap'], '+.3f')}，六個位移合併的標準差 {num(reference['pooled_std'], '.3f')}，"
            f"門檻 t(0.975, {reference['dof']}) × s × √(2/3) = {num(reference['threshold'], '.3f')}：前提（差超過門檻）{holds}。",
            "", "每個網路以自己 w = 1 的格位為 0、主值的格位為 1；下表是三個種子的平均。",
            "", "| w | U-Net：被推動的距離 | 位置 | 離軸量 | DiT：被推動的距離 | 位置 | 離軸量 | DiT ÷ U-Net |", "|---|---|---|---|---|---|---|---|",
        ]
        for grid_w in sorted({row["w"] for row in summary["axes"]}):
            cells_of = {backbone: [row for row in summary["axes"] if (row["backbone"], row["w"]) == (backbone, grid_w)]
                        for backbone in guidance.BACKBONES}
            means = {backbone: {key: _average([row[key] for row in rows]) for key in ("displacement", "position", "off_axis")}
                     for backbone, rows in cells_of.items()}
            lines.append(
                f"| {grid_w:g} | " + " | ".join(
                    f"{num(means[b]['displacement'], '.2f')} | {num(means[b]['position'], '.2f')} | {unsigned_zero(means[b]['off_axis'], '.3f')}"
                    for b in guidance.BACKBONES)
                + f" | {num(_ratio(means['dit']['displacement'], means['unet']['displacement']), '.2f')} |")
            for backbone, rows in cells_of.items():
                for row in rows:
                    for key in ("displacement", "position", "off_axis"):
                        csv_rows.append(["axis", grid_w, row["set_id"], backbone, f"s{row['seed']}", key, row[key]])
        lines += ["", "量尺的地板：同一個 w 上兩個集合之間的距離（初始雜訊不同）。「種子之間」是同骨幹的三對種子的平均，"
                      "「骨幹之間」是同一個種子序號的三對的平均。",
                  "", "| w | U-Net 種子之間 | DiT 種子之間 | 骨幹之間 |", "|---|---|---|---|"]
        for row in summary["floors"]:
            lines.append(f"| {row['w']:g} | {num(row['unet'], '.2f')} | {num(row['dit'], '.2f')} | {num(row['between'], '.2f')} |")
            for key in ("unet", "dit", "between"):
                csv_rows.append(["floor", row["w"], "", key, "", "distance", row[key]])
        for key, value in reference.items():
            csv_rows.append(["reference", w, "", "", "", key, value])

        if summary["swaps"]:
            lines += ["", "## Phase 17 的交換集合在這把尺上（事後量的描述）", "",
                      "交換的引導向量是一個網路的條件預測減另一個網路的無條件預測。這些集合在量尺訂出來之前就存在，所以這一節不下判定。"]
            lines += swap_ruler_lines(summary)
            for row in summary["swaps"]:
                item = row["item"]
                for key in ("displacement", "position", "off_axis", "own", "to_uncond_cell"):
                    csv_rows.append(["swap", item.w, item.set_id, item.kind, f"{item.cond}|{item.uncond}", key, row[key]])

        # 2 × 2：條件預測的來源 × 無條件分支（交換）或引導向量（移植）的來源，格子裡是被推動的距離的平均
        def grid(rows: list[dict], first: str, second: str) -> dict[tuple[str, str], float | None]:
            return {(a, b): _average([row["displacement"] for row in rows
                                      if (getattr(row["item"], first), getattr(row["item"], second)) == (a, b)])
                    for a in guidance.BACKBONES for b in guidance.BACKBONES}

        if summary["transplants"]:
            state = {True: "通過", False: "**不通過：跨骨幹的移植不跑**", None: "未定（對照還沒有齊）"}[summary["validity"]]
            lines += [
                "", f"## 移植：條件預測來自一個網路，引導向量整個來自另一個（{knob_text('w', w)}）", "",
                "引導向量是另一個網路自己的兩個分支之差，所以兩個網路條件預測之間的差不在裡面——交換的引導向量帶著它，移植沒有。"
                "φ 把一組被推動的距離放在兩個純模型之間：0 是與條件網路自己的一樣，1 是與引導向量來源那個骨幹的一樣。"
                "超過一半的集合（含對照）離軸時，φ 與由它讀出來的標籤都不寫，只列位移、位置與離軸量。"
                f"有效性：兩組對照都在軸上而且 |φ| ≤ 1/3。歸因：跨骨幹的集合都在軸上而且 φ ≥ 2/3 是「隨引導向量走」，"
                "都在軸上而且 φ ≤ 1/3 是「隨條件預測走」，其他情形照數字報告。對照每個骨幹只有一組配對；跨骨幹的三組配對共用網路，不是獨立的重複。",
                "", f"有效性：{state}。" + ("有集合含非有限值（valid = false），量不出位移：" + "、".join(
                    f"`{name}`" for name in summary["transplant_invalid"]) + "。" if summary["transplant_invalid"] else ""),
            ]
            if not summary["transplant_labels"]:
                lines.append("**超過一半的集合離軸：量尺的前提不成立，下面只列數字，不套用 φ 的標籤。**")
            elif summary["attribution"] is not None:
                lines.append(f"歸因：**{TRANSPLANT_ATTRIBUTION_TEXT[summary['attribution']]}**。")
            lines += ["", "| 集合 | 種類 | 條件預測 | 引導向量 | 被推動的距離 | 軸上的位置 | 離軸量 | φ | 到引導網路自己那一格的距離 | "
                      + " | ".join(title for title, *_ in VECTOR_SET_METRICS) + " |",
                      "|---|---|---|---|---|---|---|---|---|" + "---|" * len(VECTOR_SET_METRICS)]
            for row in summary["transplants"]:
                item, record = row["item"], row["record"]
                score = row["score"] if summary["transplant_labels"] else None
                lines.append(
                    f"| `{item.set_id}` | {VECTOR_KIND_TEXT[item.kind]} | {BACKBONE_TEXT[item.base]} s{item.base_seed} | "
                    f"{BACKBONE_TEXT[item.guide]} s{item.guide_seed} | {num(row['displacement'], '.2f')} | {num(row['position'], '.2f')} | "
                    f"{unsigned_zero(row['off_axis'], '.3f')} | {num(score, '.2f')} | {num(gvec.distance(row['fd_guide']) if 'fd_guide' in row else None, '.2f')} | "
                    + " | ".join(num(value(record), spec) for _, value, spec in VECTOR_SET_METRICS) + " |")
                # 標籤不套用時 φ 也不寫：md 與 csv 是同一個規則的兩份輸出
                for key, value in (("displacement", row["displacement"]), ("position", row["position"]), ("off_axis", row["off_axis"]),
                                   ("score", score)):
                    csv_rows.append(["transplant", w, item.set_id, item.kind, f"{item.base}+{item.guide}", key, value])
                for title, value, _ in VECTOR_SET_METRICS:
                    csv_rows.append(["transplant", w, item.set_id, item.kind, f"{item.base}+{item.guide}", title, value(record)])
            csv_rows.append(["transplant", w, "", "", "", "valid", summary["validity"]])
            csv_rows.append(["transplant", w, "", "", "", "attribution", summary["attribution"] if summary["transplant_labels"] else None])
            swap_grid = grid(swap_ruler_rows(summary, w), "cond", "uncond")
            transplant_grid = grid(summary["transplants"], "base", "guide")
            lines += [
                "", "被推動的距離，各組的平均。列是條件預測的來源；欄是另一半的來源——交換是無條件分支，移植是引導向量。"
                "對角線是對照（兩個網路同骨幹、不同種子）。兩張表只差「兩個骨幹條件預測的差」有沒有混在引導向量裡。",
                "", "| 條件預測 | 交換：無條件分支 U-Net | 交換：DiT | 移植：引導向量 U-Net | 移植：DiT | 純模型自己 |", "|---|---|---|---|---|---|",
            ]
            for a in guidance.BACKBONES:
                own = reference["d_unet"] if a == "unet" else reference["d_dit"]
                lines.append(f"| {BACKBONE_TEXT[a]} | " + " | ".join(num(g[(a, b)], ".2f") for g in (swap_grid, transplant_grid)
                                                                     for b in guidance.BACKBONES) + f" | {num(own, '.2f')} |")
                for label, g in (("swap", swap_grid), ("transplant", transplant_grid)):
                    for b in guidance.BACKBONES:
                        csv_rows.append(["grid", w, "", label, f"{a}|{b}", "displacement", g[(a, b)]])

        if summary["windows"]:
            half = gvec.STEPS // 2
            lines += [
                "", f"## 時間窗：只在取樣的一段開引導（{knob_text('w', w)}，其餘步驟 w = 1）", "",
                f"每個網路自己取樣，引導只開在 {gvec.STEPS} 步的前 {half} 步（高雜訊）或後 {half} 步（低雜訊）；沒有任何跨網路的東西。"
                "「多出來的量」是 DiT 被推動的距離減 U-Net 的（各三個種子的平均），ψ 是它除以全程引導時多出來的量 D_D − D_U。",
                "**讀這一節之前**：(1) 前後各半不是等量的切法：高雜訊那一段每一步走的距離大得多。"
                "(2) 只開後半時，引導作用在沒有被引導過的狀態上，與全程引導時後半看到的狀態不同。"
                "(3) 引導不是可加的，兩段各自多出來的量相加不必等於全程。",
                "",
            ]
            if not summary["window_labels"]:
                lines.append("**超過一半的集合離軸：量尺的前提不成立，下面只列數字，不套用 ψ 的標籤。**")
            else:
                lines.append(f"結局：**{WINDOW_OUTCOME_TEXT[summary['window_outcome']]}**"
                             "（ψ_前 ≥ 2/3 而且 ψ_後 ≤ 1/3 是高雜訊那一段就夠，反過來是低雜訊那一段就夠；兩個都 ≥ 2/3 是任一段都夠，"
                             "兩個都 ≤ 1/3 是兩段都要）。")
            lines += ["", "| 引導開在 | U-Net 被推動的距離 | DiT | 多出來的量 | ψ | 兩個骨幹之間的距離 |", "|---|---|---|---|---|---|"]
            floor = {row["w"]: row["between"] for row in summary["floors"]}
            lines.append(f"| 不開（w = 1） | 0 | 0 | 0 | — | {num(floor.get(1.0), '.2f')} |")
            for window in gvec.WINDOWS:
                row = summary["by_window"][window]
                score = row["score"] if summary["window_labels"] else None
                lines.append(f"| {WINDOW_TEXT[window]} | {num(row['unet'], '.2f')} | {num(row['dit'], '.2f')} | {num(row['excess'], '+.2f')} | "
                             f"{num(score, '.2f')} | {num(row['between'], '.2f')} |")
                for key, value in (("unet", row["unet"]), ("dit", row["dit"]), ("excess", row["excess"]), ("score", score),
                                   ("between", row["between"])):
                    csv_rows.append(["window", w, "", window, "", key, value])
            lines.append(f"| 全程 | {num(reference['d_unet'], '.2f')} | {num(reference['d_dit'], '.2f')} | {num(reference['gap'], '+.2f')} | 1 | "
                         f"{num(floor.get(w), '.2f')} |")
            csv_rows.append(["window", w, "", "", "", "outcome", summary["window_outcome"] if summary["window_labels"] else None])
            lines += ["", "| 集合 | 骨幹 | 引導開在 | 被推動的距離 | 軸上的位置 | 離軸量 | " + " | ".join(title for title, *_ in VECTOR_SET_METRICS) + " |",
                      "|---|---|---|---|---|---|" + "---|" * len(VECTOR_SET_METRICS)]
            for row in summary["windows"]:
                item, record = row["item"], row["record"]
                lines.append(f"| `{item.set_id}` | {BACKBONE_TEXT[item.base]} s{item.base_seed} | {WINDOW_TEXT[item.window]} | "
                             f"{num(row['displacement'], '.2f')} | {num(row['position'], '.2f')} | {unsigned_zero(row['off_axis'], '.3f')} | "
                             + " | ".join(num(value(record), spec) for _, value, spec in VECTOR_SET_METRICS) + " |")
                for key in ("displacement", "position", "off_axis"):
                    csv_rows.append(["window", w, item.set_id, item.window, item.base, key, row[key]])
                for title, value, _ in VECTOR_SET_METRICS:
                    csv_rows.append(["window", w, item.set_id, item.window, item.base, title, value(record)])

        # 像素統計：已存的集合來自補記，移植與時間窗的來自它們自己的紀錄；同一類的幾組取平均
        pixel_groups: list[tuple[str, list[dict]]] = []
        stored_pixel = summary["stored"].get("pixel", {})
        for backbone in guidance.BACKBONES:
            for grid_w in sorted({row["w"] for row in summary["axes"]}):
                ids = [row["set_id"] for row in summary["axes"] if (row["backbone"], row["w"]) == (backbone, grid_w)]
                pixel_groups.append((f"{BACKBONE_TEXT[backbone]}，{knob_text('w', grid_w)}", [stored_pixel[i] for i in ids if i in stored_pixel]))
        for swap_w in sorted({row["item"].w for row in summary["swaps"]}):
            for cond in guidance.BACKBONES:
                for uncond in guidance.BACKBONES:
                    ids = [row["item"].set_id for row in swap_ruler_rows(summary, swap_w) if (row["item"].cond, row["item"].uncond) == (cond, uncond)]
                    pixel_groups.append((f"交換：條件 {BACKBONE_TEXT[cond]}、無條件 {BACKBONE_TEXT[uncond]}，{knob_text('w', swap_w)}",
                                         [stored_pixel[i] for i in ids if i in stored_pixel]))
        for base in guidance.BACKBONES:
            for guide in guidance.BACKBONES:
                pixel_groups.append((f"移植：條件預測 {BACKBONE_TEXT[base]}、引導向量 {BACKBONE_TEXT[guide]}",
                                     [row["record"]["pixel"] for row in summary["transplants"] if (row["item"].base, row["item"].guide) == (base, guide)]))
        for base in guidance.BACKBONES:
            for window in gvec.WINDOWS:
                pixel_groups.append((f"時間窗：{BACKBONE_TEXT[base]}，{WINDOW_TEXT[window]}",
                                     [row["record"]["pixel"] for row in summary["windows"] if (row["item"].base, row["item"].window) == (base, window)]))
        pixel_groups = [(label, blocks) for label, blocks in pixel_groups if blocks]
        if pixel_groups:
            lines += ["", "## 像素統計", "",
                      "每一類集合的平均，[0, 1] 的尺度：每張影像平均亮度在影像之間的標準差、每張影像內像素標準差的平均、相鄰像素差的均方根。"
                      "它們說一組「怎麼不一樣」，不進任何判讀。",
                      "", "| 集合 | 組數 | " + " | ".join(text for _, text in PIXEL_COLUMNS) + " |", "|---|---|" + "---|" * len(PIXEL_COLUMNS)]
            for label, blocks in pixel_groups:
                values = [_average([block[key] for block in blocks]) for key, _ in PIXEL_COLUMNS]
                lines.append(f"| {label} | {len(blocks)} | " + " | ".join(num(v, ".4f") for v in values) + " |")
                for (key, _), value in zip(PIXEL_COLUMNS, values):
                    csv_rows.append(["pixel", None, label, "", "", key, value])

    if groups:
        lines += [
            "", "## 類別掃描：引導向量在相同的狀態上差在哪裡", "",
            "不取樣。在同一批狀態上，六個網路各算十個類別的條件預測與一個無條件預測；下面每個骨幹是它三個網路的平均，能量是每個輸入維度的平均。"
            "無條件預測投影到十個類別預測的仿射包（權重和為 1）：引導向量因此拆成**包內**（類別預測之間的差張得出來的部分）"
            "與**包外**（與任何兩個類別預測之差都正交）兩份，能量相加等於引導向量的能量；只有這一組當成分解來讀。"
            "「跨種子重現」是同骨幹兩個種子在同一個狀態上的內積：兩個獨立訓練的網路都有的那一份；能量減它是種子自己的（種子的雜訊與數值誤差）。"
            "「平面內」是引導向量落在「狀態本身與條件預測」那個平面上的比例（增益型的成分）。"
            "「自己那一類的權重」是仿射權重裡落在影像自己那一類的那一個，十個類別預測太接近、權重定不出來的時間步記「—」。"
            "這一節只說 DiT 的引導向量在哪裡比 U-Net 大，不下判定。",
        ]
        for key, label, stats in groups:
            lines += ["", f"### {label}", "",
                      "| t | 引導向量 U-Net | DiT | DiT ÷ U-Net | 兩個骨幹的餘弦 | 平面內 U-Net | DiT | 自己那一類的權重 U-Net | DiT | 類別之間的離散 U-Net | DiT |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for t, row in stats.items():
                unet, dit = row["unet"], row["dit"]
                lines.append(
                    f"| {t} | {num(unet['guidance'], '.3e')} | {num(dit['guidance'], '.3e')} | {num(_ratio(dit['guidance'], unet['guidance']), '.2f')} | "
                    f"{num(row['cosine'], '.2f')} | {num(_ratio(unet['plane'], unet['guidance']), '.3f')} | {num(_ratio(dit['plane'], dit['guidance']), '.3f')} | "
                    f"{num(unet['weight'], '.3f')} | {num(dit['weight'], '.3f')} | {num(unet['between_class'], '.3e')} | {num(dit['between_class'], '.3e')} |")
            lines += ["", "DiT 多出來的引導能量（DiT − U-Net）落在哪一份；四份相加等於第一欄。右邊四欄是每個骨幹自己的拆法。",
                      "", "| t | DiT − U-Net | 包內：跨種子重現 | 包內：種子自己的 | 包外：跨種子重現 | 包外：種子自己的 | 包內佔引導向量 U-Net | DiT | 包外裡跨種子重現的比例 U-Net | DiT |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for t, row in stats.items():
                unet, dit = row["unet"], row["dit"]
                parts = []
                for part in ("inside", "outside"):
                    shared = _difference(dit["shared"][part], unet["shared"][part])
                    own = _difference(_difference(dit[part], dit["shared"][part]), _difference(unet[part], unet["shared"][part]))
                    parts += [shared, own]
                lines.append(
                    f"| {t} | {num(_difference(dit['guidance'], unet['guidance']), '+.3e')} | " + " | ".join(num(v, "+.3e") for v in parts)
                    + f" | {num(_ratio(unet['inside'], unet['guidance']), '.3f')} | {num(_ratio(dit['inside'], dit['guidance']), '.3f')} | "
                    f"{num(_ratio(unet['shared']['outside'], unet['outside']), '.3f')} | {num(_ratio(dit['shared']['outside'], dit['outside']), '.3f')} |")
            lines += ["", "四個空間頻段（每個通道的整張平均、切成 4 × 4 格的區塊平均、切成 16 × 16 格的區塊平均、剩下的；四段相加等於引導向量的能量）："
                          "左邊是每一段 DiT ÷ U-Net 的比，右邊是多出來的能量落在每一段的份量。",
                      "", "| t | " + " | ".join(f"DiT ÷ U-Net：{SWEEP_BAND_TEXT[b]}" for b in gvec.BAND_NAMES) + " | "
                      + " | ".join(f"DiT − U-Net：{SWEEP_BAND_TEXT[b]}" for b in gvec.BAND_NAMES) + " |",
                      "|---|" + "---|" * (2 * len(gvec.BAND_NAMES))]
            for t, row in stats.items():
                unet, dit = row["unet"]["bands"]["guidance"], row["dit"]["bands"]["guidance"]
                lines.append(f"| {t} | " + " | ".join(num(_ratio(d, u), ".2f") for d, u in zip(dit, unet)) + " | "
                             + " | ".join(num(_difference(d, u), "+.3e") for d, u in zip(dit, unet)) + " |")
            for t, row in stats.items():
                csv_rows.append(["sweep", None, key, "", f"t={t}", "cosine", row["cosine"]])
                for backbone in guidance.BACKBONES:
                    entry = row[backbone]
                    for name in gvec.SWEEP_ENERGIES:
                        csv_rows.append(["sweep", None, key, backbone, f"t={t}", name, entry[name]])
                    csv_rows.append(["sweep", None, key, backbone, f"t={t}", "weight_true", entry["weight"]])
                    for part in gvec.SWEEP_PARTS:
                        csv_rows.append(["sweep", None, key, backbone, f"t={t}", f"shared_{part}", entry["shared"][part]])
                        for band, value in zip(gvec.BAND_NAMES, entry["bands"][part]):
                            csv_rows.append(["sweep", None, key, backbone, f"t={t}", f"band_{part}_{band}", value])
    md_path = TABLES_DIR / "guidance_vector.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = write_csv_table(TABLES_DIR / "guidance_vector.csv", ["section", "w", "name", "kind", "group", "quantity", "value"], csv_rows)
    return md_path, csv_path


def make_f17(cells: list[dict]) -> dict | None:
    """F17：每一組被推動的距離與它在引導軸上的位置，加上類別掃描的引導能量對 t。"""
    if not is_primary_directory():
        return None
    summary = vector_summary()
    groups = sweep_groups(vector_records("sweeps"))
    if summary is None and not groups:
        return None
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    colours = {"unet": "#1f77b4", "dit": "#ff7f0e"}
    if summary is not None:
        w = summary["w"]
        # 每一類集合一欄：(欄名, 條件預測的骨幹, 種類, 那幾組)。顏色是骨幹，記號是種類
        markers = {"pure": "o", "swap": "s", "transplant": "^", "window": "D"}
        english = {"pure": "own cell at w", "swap": "branch swap (Phase 17)", "transplant": "transplant", "window": "window"}
        columns: list[tuple[str, str, str, list[dict]]] = []
        for backbone in guidance.BACKBONES:
            pure = [row for row in summary["axes"] if (row["backbone"], row["w"]) == (backbone, w)]
            columns.append((f"{BACKBONE_SHORT[backbone]}", backbone, "pure", pure))
        for kind, first, second, mark in (("swap", "cond", "uncond", "|"), ("transplant", "base", "guide", "+g")):
            rows = swap_ruler_rows(summary, w) if kind == "swap" else summary["transplants"]
            for a in guidance.BACKBONES:
                for b in guidance.BACKBONES:
                    chosen = [row for row in rows if (getattr(row["item"], first), getattr(row["item"], second)) == (a, b)]
                    columns.append((f"{BACKBONE_SHORT[a]}{mark}{BACKBONE_SHORT[b]}", a, kind, chosen))
        for backbone in guidance.BACKBONES:
            for window in gvec.WINDOWS:
                chosen = [row for row in summary["windows"] if (row["item"].base, row["item"].window) == (backbone, window)]
                columns.append((f"{BACKBONE_SHORT[backbone]} {window}", backbone, "window", chosen))
        columns = [column for column in columns if column[3]]
        for index, (_, backbone, kind, rows) in enumerate(columns):
            axes[0].scatter([index] * len(rows), [row["displacement"] for row in rows], s=30, color=colours[backbone], marker=markers[kind])
            axes[1].scatter([row["position"] for row in rows], [row["off_axis"] for row in rows], s=30, color=colours[backbone],
                            marker=markers[kind])
        for kind in dict.fromkeys(kind for _, _, kind, _ in columns):
            axes[1].scatter([], [], s=30, color="#777", marker=markers[kind], label=english[kind])
        axes[1].legend(fontsize=7)
        reference = summary["reference"]
        for backbone, value in (("unet", reference["d_unet"]), ("dit", reference["d_dit"])):
            axes[0].axhline(value, color=colours[backbone], linewidth=0.9, linestyle="--")
        axes[0].set_xticks(range(len(columns)))
        axes[0].set_xticklabels([label for label, *_ in columns], fontsize=7, rotation=60, ha="right")
        axes[1].axhline(gvec.ON_AXIS_BOUND, color="#999", linewidth=0.8, linestyle=":")
        for level in (0.0, 1.0):
            axes[1].axvline(level, color="#555", linewidth=0.8)
    axes[0].set_title("displacement of each set (sqrt FD to its own w = 1 set)", fontsize=10)
    axes[0].set_ylabel("displacement", fontsize=8)
    axes[1].set_title("position on the guidance axis vs off-axis part", fontsize=10)
    axes[1].set_xlabel("position (0 = own w = 1 set, 1 = own cell at w)", fontsize=8)
    axes[1].set_ylabel("off-axis part (squared, in axis lengths)", fontsize=8)
    styles = {"real": "-", "trajectory_unet": "--", "trajectory_dit": ":"}
    states = {"real": "noised real images", "trajectory_unet": "U-Net trajectories", "trajectory_dit": "DiT trajectories"}
    for key, _, stats in groups:
        ts = list(stats)
        if key == "real":
            for backbone in guidance.BACKBONES:
                for part, style in (("guidance", "-"), ("inside", "--"), ("outside", ":")):
                    axes[2].plot(ts, [stats[t][backbone][part] for t in ts], marker="o", markersize=3, linestyle=style,
                                 color=colours[backbone], label=f"{BACKBONE_TEXT[backbone]}: {part}")
        axes[3].plot(ts, [_ratio(stats[t]["dit"]["guidance"], stats[t]["unet"]["guidance"]) for t in ts], marker="o", markersize=3,
                     linestyle=styles[key], color="#333", label=f"total, {states[key]}")
        axes[3].plot(ts, [_ratio(stats[t]["dit"]["inside"], stats[t]["unet"]["inside"]) for t in ts], marker="s", markersize=3,
                     linestyle=styles[key], color="#2ca02c", label=f"in-hull part, {states[key]}")
    axes[2].set_yscale("log")
    axes[2].set_title("guidance vector energy (noised real images)", fontsize=10)
    axes[3].axhline(1.0, color="#999", linewidth=0.8)
    axes[3].set_title("guidance vector energy, DiT / U-Net", fontsize=10)
    for axis in axes[2:]:
        axis.set_xlabel("timestep t", fontsize=8)
        if groups:
            axis.legend(fontsize=6)
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    path = _save(figure, FIGURES_DIR / "guidance_vector.png")
    return {
        "figure_id": "F17",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "caption": (
            "F17 引導向量的診斷。左一：每一組被推動的距離（到條件網路自己 w = 1 那一格的 FD 開根號），一欄一類集合，一點一組；"
            "顏色是條件預測來自哪個骨幹（藍 U-Net、橘 DiT），虛線是兩個純模型的平均。欄名的「U」「D」是純模型自己的格位，"
            "「U|D」是 Phase 17 的交換（條件分支 U-Net、無條件分支 DiT），「U+gD」是移植（條件預測 U-Net、引導向量 DiT），"
            "「U first」「U last」是只在前半或後半開引導。"
            f"左二：同樣那些集合在引導軸上的位置與離軸量，記號是集合的種類，點線是「在軸上」的界線 {gvec.ON_AXIS_BOUND:g}。"
            "右二：類別掃描在真實影像加噪後的點上，引導向量的能量（實線）與它的包內（虛線）、包外（點線）兩份。"
            "右一：DiT 對 U-Net 的能量比，黑色是整個引導向量、綠色是包內的那一份；實線是真實影像加噪後的點，虛線與點線是兩個骨幹各自的取樣軌跡。"
            "判讀的界線與結論見 `results/tables/guidance_vector.md`。" + CAPTION_CAVEAT
        ),
    }


# 這兩節的產生函式定義在 `F_SERIES` 建立之後，所以在這裡才接上去；順序就是圖號的順序。
F_SERIES += [make_f12, make_f13, make_f14, make_f15, make_f16, make_f17]


def study_main(smoke: bool) -> int:
    """`study = main`（Phase 12）與 `study = primary`（Phase 13 起）的 CIFAR-10 目錄：主表與檢視頁（plan.md §4.10 的 Phase 12 與 Phase 13 到 16 段）。"""
    profile = get_profile(smoke)
    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}（{profile.train.epochs} 個 epoch）")
    print(f"results : {RESULTS_DIR.resolve()}")
    cells = load_cells()
    print(f"cells   : {len(cells)}/{len(build_matrix(profile.evaluation))} 格（有效 {sum(1 for c in cells if c.get('valid', True))}）")
    for warning in slow_epoch_warnings():
        print(warning)
    # F 系列與 Phase 12 的預算探針圖（§4.10 的 Phase 12 段）；每張圖的輸入不齊就自己跳過。
    f_records = build_f_series(cells)
    print(f"F 系列  : {len(f_records)} 張（{', '.join(r['figure_id'] for r in f_records)}）")
    merge_f_series_into_log(f_records)
    for path in write_study_main_table(cells, profile):
        print(f"已寫入 {path}")
    # Phase 17 的表（§4.10）：只有主資料集目錄、而且輸入齊備時才寫。
    for path in (*write_integrator_tables(cells), *write_combination_tables(cells), *write_dit_guidance_tables(cells)):
        print(f"已寫入 {path}")
    # Phase 18 的表（§4.10），條件相同。
    for path in (*write_integrator_factor_tables(cells), *write_latent_dit_control_tables(cells), *write_guidance_vector_tables()):
        print(f"已寫入 {path}")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(build_study_index(cells, profile), encoding="utf-8")
    print(f"已寫入 {INDEX_PATH}")
    return 0


def pilot_main(smoke: bool) -> int:
    """在 `study = pilot` 的 CIFAR-10 目錄裡只寫先導的輸出（plan.md §4.10）：`pilot.{md,csv}` 與先導的 `index.html`。"""
    profile = get_profile(smoke)
    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"results : {RESULTS_DIR.resolve()}")
    print(f"tables  : {TABLES_DIR}")
    print(f"figures : {FIGURES_DIR}")
    cells = load_cells()
    print(f"cells   : {len(cells)} 格（有效 {sum(1 for c in cells if c.get('valid', True))}）")
    for warning in slow_epoch_warnings():
        print(warning)
    for path in write_pilot_tables(cells, profile):
        print(f"已寫入 {path}")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(build_pilot_index(cells, profile), encoding="utf-8")
    print(f"已寫入 {INDEX_PATH}")
    return 0


def main() -> int:
    """依工作目錄的標記檔分流：CIFAR-10 的目錄交給 `study_main` 或 `pilot_main`，其餘是 MNIST 根目錄的完整輸出。

    MNIST 根目錄寫 `all_cells.csv`、主表、Phase 8 到 10 的表、README 的標記區塊、F 系列與兩份檢視頁。
    分流放在最前面：CIFAR-10 的目錄有自己的列組與表（plan.md §4.10），MNIST 這條路徑上的表與 README 區塊不屬於它們。
    """
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生表格、F 系列圖與 index.html")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        use_smoke_outputs()
    # CIFAR-10 的目錄只寫自己那一份（plan.md §4.10），MNIST 的表、F 圖與 README 都不碰；
    # 先導目錄寫先導表，`study = main` 的研究目錄與 `study = primary` 的主資料集目錄寫三種子的主表與後續各期的表。
    marker = run_marker()
    if marker.dataset == "cifar10":
        # `main`（Phase 12）與 `primary`（Phase 13 起）共用同一條輸出路徑，主表的列組與標題不同；
        # Phase 17、18 的表各自檢查輸入，只在主資料集目錄產生。
        return study_main(args.smoke) if marker.study in ("main", "primary") else pilot_main(args.smoke)

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"results : {RESULTS_DIR.resolve()}")
    print(f"tables  : {TABLES_DIR}")
    print(f"figures : {FIGURES_DIR}")

    cells = load_cells()
    valid_count = sum(1 for c in cells if c.get("valid", True))
    print(f"cells   : {len(cells)} 格（有效 {valid_count}）")
    for warning in (*slow_epoch_warnings(), *slowed_throughout_warnings()):
        print(warning)
    f_records = build_f_series(cells)
    print(f"F 系列  : {len(f_records)} 張")
    merge_f_series_into_log(f_records)

    csv_path = write_all_cells_csv(cells)
    evaluation = get_profile(args.smoke).evaluation
    table_path, table_csv = write_main_table(cells, evaluation.w_main, evaluation)
    print(f"已寫入 {csv_path}")
    print(f"已寫入 {table_path}")
    print(f"已寫入 {table_csv}")
    # 主表以外的表（§4.10）：Phase 8 的等效 w、消融、VAE 似然與未銳利化操作點的 csv，Phase 9 的穩健性，
    # Phase 10 的訓練成本。都只讀 results/。
    for path in (*write_equivalent_w_tables(cells), *write_ablation_tables(cells), write_vae_likelihood_table(likelihood_rows()),
                 write_unsharpened_csv(unsharpened_rows(cells)), *write_robustness_tables(cells), *write_train_cost_tables()):
        print(f"已寫入 {path}")
    # README 的主表與實測時間也是衍生物；冒煙模式不碰倉庫根目錄的 README。
    if not args.smoke:
        updated = write_readme_blocks(cells, evaluation.w_main, evaluation=evaluation)
        print(f"已更新 README.md 的 {updated} 個標記區塊" if updated else "README.md 沒有標記區塊，略過")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # figures/ 底下是衍生檔，允許覆寫（plan.md §4.10 規則 7）。
    page = build_index(evaluation)
    INDEX_PATH.write_text(page, encoding="utf-8")
    print(f"\n已寫入 {INDEX_PATH}")
    portable = write_portable_index(page)
    size = portable.stat().st_size / 2**20
    print(f"已寫入 {portable}（{size:.1f} MB，圖片已內嵌，可直接傳到其他裝置離線觀看）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
