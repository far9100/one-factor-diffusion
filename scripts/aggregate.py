# 表格、F 系列圖與 figures/index.html（plan.md §4.10）。
"""只讀 `results/`，把已經記錄下來的數字整理成表格與檢視頁。

與 `figures.py` 嚴格分工（plan.md §4.10 規則 1）：這支腳本**永遠不載入 checkpoint
或生成集合**。理由是 §2.3 第 4 條——表格與圖裡的每個數字都必須能回到某個 JSON。
如果這支腳本能自己跑模型，就可能產生一個沒有任何 JSON 記錄過的數字，
而那種數字事後無法查證是用什麼設定算出來的。

Phase 1F 只做 `index.html` 的骨架：列出目前存在的東西即可。表格與 F 系列圖依
plan.md §5 在 Phase 2 之後隨著 cell JSON 出現而長出來。

頁面上的散文一律繁體中文（plan.md §2.2 第 2 條）。中文放在 HTML 而不是 PNG 裡，
是因為 matplotlib 的預設字型沒有中文字符（plan.md §4.10 規則 2）——瀏覽器沒有這個問題。
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from genlab.config import get_profile
from genlab.utils import git_commit, read_json, setup_runtime, utc_timestamp

RESULTS_DIR = Path("results")
CELLS_DIR = RESULTS_DIR / "cells"
TRAIN_DIR = RESULTS_DIR / "train"
REFERENCE_DIR = RESULTS_DIR / "reference"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = Path("figures")
INDEX_PATH = FIGURES_DIR / "index.html"

# V 圖依軸向分組（plan.md §4.10 的檢視頁）。Phase 1F 只有基準這一組是實際存在的。
AXIS_GROUPS = [
    ("baseline", "基準 DDPM", ["V4", "V6", "V10"]),
    ("A", "軸向 A：DDIM 取樣器", []),
    ("B", "軸向 B：Flow Matching 目標", []),
    ("C", "軸向 C：潛空間", []),
    ("D", "軸向 D：DiT 骨幹", []),
]

STYLE = """
body { font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
       max-width: 1100px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.7;
       color: #1a1a1a; background: #fdfdfc; }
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
th, td { border: 1px solid #ddd; padding: 0.3rem 0.6rem; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f4f4f2; }
"""


def esc(value: object) -> str:
    return html.escape(str(value))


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

# 主表比較的五個設定（§4.7 結尾、§4.10 的 F1）。順序固定，這樣表格逐次可比。
MAIN_CONFIGURATIONS = [
    ("baseline", "ddpm_unet_pixel", "ancestral", 1000),
    ("A: ddim50", "ddpm_unet_pixel", "ddim", 50),
    ("B: euler50", "fm_unet_pixel", "euler", 50),
    ("C: latent", "ddpm_unet_latent", "ancestral", 1000),
    ("D: DiT", "ddpm_dit_pixel", "ancestral", 1000),
]


def dig(data: dict, path: str):
    """依點分隔的路徑取值；中途缺鍵就回 None。"""
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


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
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / "all_cells.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([title for title, _ in CELL_COLUMNS])
        for cell in cells:
            writer.writerow(["" if (v := dig(cell, p)) is None else v for _, p in CELL_COLUMNS])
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


def write_main_table(cells: list[dict], w_main: float) -> Path:
    """五個主設定在 `w_main` 上的比較，數字是三個種子的 mean ± std（§4.7）。

    只納入 `valid` 的格位。參考列（真實天花板、judge、real-vs-real）附在最後——
    沒有它們，TSTR 的絕對數字沒有刻度。
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        ("TSTR", "tstr.accuracy", ".4f"),
        ("TRTS", "trts.accuracy", ".4f"),
        ("FD", "features.fd", ".2f"),
        ("density", "features.prdc.density", ".3f"),
        ("coverage", "features.prdc.coverage", ".3f"),
        ("mem_rate", "memorization.mem_rate", ".4f"),
    ]
    single = [
        ("參數", "efficiency.params", "{:,}"),
        ("GFLOPs/張", None, "{:.1f}"),
        ("NFE", "efficiency.nfe", "{}"),
        ("訓練秒數", "efficiency.train_seconds", "{:.0f}"),
        ("生成秒數", "efficiency.gen_seconds", "{:.0f}"),
    ]

    lines = [
        f"# 主表（w = {w_main:g}）",
        "",
        "數字為三個訓練種子的 mean ± std；只有一個種子時不顯示 ±。",
        "",
        "指標的注意事項（plan.md §4.7 第 3 項）：FD 與 PRDC 量在本專案自己訓練的 MNIST 分類器的",
        "256 維特徵空間裡，只在本專案內部可比，**不能**與論文的 Inception-FID 或 DINO 數字比較。",
        "`mem_rate` 稱為 train-set proximity rate：CFG 的 w 越大，樣本越靠近訓練集的密集區，",
        "所以它會隨 w 上升，原因與抄襲無關（§4.7 第 4 項）。",
        "",
        "| 設定 | " + " | ".join(t for t, _, _ in columns) + " | " + " | ".join(t for t, _, _ in single) + " |",
        "|---" * (1 + len(columns) + len(single)) + "|",
    ]

    for label, model, sampler, steps in MAIN_CONFIGURATIONS:
        group = [
            c for c in cells
            if c.get("valid", True)
            and c["model"] == model and c["sampler"] == sampler and c["steps"] == steps
            and c["w"] == w_main
        ]
        if not group:
            lines.append(f"| {label} | " + " | ".join(["—"] * (len(columns) + len(single))) + " |")
            continue
        row = [f"{label} (n={len(group)})"]
        for _, path, spec in columns:
            row.append(format_pm(*mean_std([dig(c, path) for c in group if dig(c, path) is not None]), spec))
        first = group[0]
        for title, path, fmt in single:
            if title == "GFLOPs/張":
                gflops = dig(first, "efficiency.gflops_forward")
                nfe = dig(first, "efficiency.nfe")
                row.append(fmt.format(gflops * nfe) if gflops and nfe else "—")
            else:
                value = dig(first, path)
                row.append(fmt.format(value) if value is not None else "—")
        lines.append("| " + " | ".join(row) + " |")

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

    path = TABLES_DIR / "main_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_figure_log() -> dict:
    path = FIGURES_DIR / "figures_log.json"
    if not path.exists():
        return {}
    return read_json(path).get("figures", {})


def figure_section(log: dict) -> list[str]:
    """V 系列，依軸向分組。只列出實際存在的檔案。"""
    out = ["<h2>V 系列：影像圖</h2>"]
    for _, title, ids in AXIS_GROUPS:
        out.append(f"<h3>{esc(title)}</h3>")
        # log 的每個 id 對應一份清單（V2 每格一張、V12 每個主格位一張）。
        records = [r for fid in ids for r in log.get(fid, []) if (FIGURES_DIR / r["file"]).exists()]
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
                f"<figcaption><strong>{esc(fid)}</strong>　{esc(record.get('caption', ''))}"
                f"<br><small>取樣器 {esc(record.get('sampler', '—'))}．"
                f"種子鍵 <code>{esc(record.get('seed_key', '—'))}</code>．"
                f"{record.get('seconds', 0):.1f} 秒</small></figcaption>"
                "</figure>"
            )
    return out


def cell_section() -> list[str]:
    """格位瀏覽器。Phase 2 之前 `results/cells/` 是空的。"""
    cells = sorted(CELLS_DIR.glob("*.json")) if CELLS_DIR.exists() else []
    out = ["<h2>格位</h2>"]
    if not cells:
        out.append(
            '<p class="empty">尚無格位結果。評估流程屬 Phase 2，'
            "屆時這裡會列出 §6 的 108 格，含有效性與各自的 V2 縮圖連結。</p>"
        )
        return out
    valid = sum(1 for path in cells if read_json(path).get("valid", True))
    out.append(f"<p>共 {len(cells)} 格，其中有效 {valid} 格。</p>")
    return out


def training_section() -> list[str]:
    """訓練摘要。這是 Phase 1F 唯一真的有數字的一節。"""
    runs = sorted(TRAIN_DIR.glob("*.json")) if TRAIN_DIR.exists() else []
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
            f"<td>{esc(data.get('model'))}</td>"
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
    out = ["<h2>參考數值</h2>"]
    judge = REFERENCE_DIR / "judge.json"
    params = REFERENCE_DIR / "unet_params.json"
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
    out.append(
        '<p class="empty">真實天花板與 metric sanity（含 <code>fd_floor</code>）屬 Phase 2。</p>'
    )
    return out


def build_index() -> str:
    log = load_figure_log()
    parts = [
        "<!doctype html>",
        '<html lang="zh-Hant"><head><meta charset="utf-8">',
        "<title>genlab 結果檢視</title>",
        f"<style>{STYLE}</style></head><body>",
        "<h1>genlab：MNIST 上的生成模型實作</h1>",
        f'<p class="meta">commit <code>{esc(git_commit())}</code>．'
        f"產生於 {esc(utc_timestamp())}．"
        "本頁由 <code>scripts/aggregate.py</code> 從 <code>results/</code> 產生，請勿手動編輯。</p>",
        "<p>這是本地檢視頁（plan.md §4.10 的檢視頁）：只用相對路徑、不連任何外部資源。"
        "圖上的中文說明都在這裡，PNG 內只有 ASCII 標籤——matplotlib 的預設字型沒有中文字符，"
        "燒進圖裡會讓它在別台機器上變成空框。</p>",
        "<p><strong>目前進度：</strong>Phase 1F。基準 DDPM 已訓練，"
        "V4／V6／V10 已產生；表格、F 系列圖與格位瀏覽器要等 Phase 2 的評估流程。</p>",
    ]
    parts += training_section()
    parts += figure_section(log)
    parts += cell_section()
    parts += reference_section()
    parts.append("</body></html>")
    return "\n".join(parts)


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生表格、F 系列圖與 index.html")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"results : {RESULTS_DIR.resolve()}")

    cells = load_cells()
    valid_count = sum(1 for c in cells if c.get("valid", True))
    print(f"cells   : {len(cells)} 格（有效 {valid_count}）")
    csv_path = write_all_cells_csv(cells)
    table_path = write_main_table(cells, get_profile(args.smoke).evaluation.w_main)
    print(f"已寫入 {csv_path}")
    print(f"已寫入 {table_path}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # figures/ 底下是衍生檔，允許覆寫（plan.md §4.10 規則 7）。
    INDEX_PATH.write_text(build_index(), encoding="utf-8")
    print(f"\n已寫入 {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
