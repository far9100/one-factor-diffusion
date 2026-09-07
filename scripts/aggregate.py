# 表格、F 系列圖與 figures/index.html（figures.md §0、§2.1、§2.3）。
"""只讀 `results/`，把已經記錄下來的數字整理成表格與檢視頁。

與 `figures.py` 嚴格分工（figures.md §0 規則 1）：這支腳本**永遠不載入 checkpoint
或生成集合**。理由是 §2.3 第 4 條——表格與圖裡的每個數字都必須能回到某個 JSON。
如果這支腳本能自己跑模型，就可能產生一個沒有任何 JSON 記錄過的數字，
而那種數字事後無法查證是用什麼設定算出來的。

Phase 1F 只做 `index.html` 的骨架：列出目前存在的東西即可。表格與 F 系列圖依
figures.md §3 在 Phase 2 之後隨著 cell JSON 出現而長出來。

頁面上的散文一律繁體中文（plan.md §2.2 第 2 條）。中文放在 HTML 而不是 PNG 裡，
是因為 matplotlib 的預設字型沒有中文字符（figures.md §0 規則 2）——瀏覽器沒有這個問題。
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from genlab.utils import git_commit, read_json, setup_runtime, utc_timestamp

RESULTS_DIR = Path("results")
CELLS_DIR = RESULTS_DIR / "cells"
TRAIN_DIR = RESULTS_DIR / "train"
REFERENCE_DIR = RESULTS_DIR / "reference"
FIGURES_DIR = Path("figures")
INDEX_PATH = FIGURES_DIR / "index.html"

# V 圖依軸向分組（figures.md §2.3）。Phase 1F 只有基準這一組是實際存在的。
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
        present = [fid for fid in ids if fid in log and (FIGURES_DIR / log[fid]["file"]).exists()]
        if not present:
            out.append('<p class="empty">尚未產生。</p>')
            continue
        for fid in present:
            record = log[fid]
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
        "<p>這是本地檢視頁（figures.md §2.3）：只用相對路徑、不連任何外部資源。"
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

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # figures/ 底下是衍生檔，允許覆寫（figures.md §0 規則 7）。
    INDEX_PATH.write_text(build_index(), encoding="utf-8")
    print(f"\n已寫入 {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
