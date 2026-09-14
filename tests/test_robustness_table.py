# aggregate.py 的 Phase 9 穩健性表（plan.md §4.7 第 6 項、§4.10）。
"""Kendall τ-b 對已知答案；把一個空間的紀錄蓋在 cell JSON 上時 TSTR 不動、TRTS 不沿用；同序與反序各得到對的判定句；
協定 judge 的一致性摘要；檢視頁的穩健性小節。"""

from __future__ import annotations

import csv

import pytest

from conftest import load_script
from genlab.matrix import make_cell_id
from genlab.utils import write_json

aggregate = load_script("aggregate")


def test_kendall_tau_b_matches_known_values() -> None:
    assert aggregate.kendall_tau_b([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == 1.0
    assert aggregate.kendall_tau_b([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0
    assert aggregate.kendall_tau_b([1, 2, 3, 4, 5], [1, 2, 3, 5, 4]) == pytest.approx(0.8)
    # 並列：x 有一對並列，τ-b = 2 / sqrt(2 · 3)
    assert aggregate.kendall_tau_b([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / 6 ** 0.5)
    assert aggregate.kendall_tau_b([1, None, 3], [1, 2, None]) is None
    assert aggregate.kendall_tau_b([1, 1, 1], [1, 2, 3]) is None
    assert [aggregate.order_verdict(t) for t in (1.0, 0.8, 0.6, 0.2, 0.0, -1.0, None)] == [
        "同序", "大致同序", "大致同序", "部分同序", "不同序", "不同序", "—",
    ]
    assert aggregate.gap_verdict(0.03, 0.01) == "高於基準"
    assert aggregate.gap_verdict(-0.03, 0.01) == "低於基準"
    assert aggregate.gap_verdict(0.015, 0.01) == "在 2 個標準誤內"
    assert aggregate.gap_verdict(0.03, None) == "—"


def test_overlay_keeps_tstr_and_never_reuses_the_judge_trts() -> None:
    cell = {"cell_id": "x", "tstr": {"accuracy": 0.9}, "trts": {"accuracy": 0.95}, "features": {"fd": 1.0}}
    [out] = aggregate.overlay_space([cell], {"x": {"features": {"fd": 7.0}, "trts": None}})
    assert out["tstr"] == {"accuracy": 0.9} and out["trts"] is None and out["features"] == {"fd": 7.0}
    assert aggregate.overlay_space([cell], {}) == []
    assert cell["features"] == {"fd": 1.0}  # 不改到原本的 cell


def _prdc(value: float) -> dict:
    return {"precision": value, "recall": value, "density": value, "coverage": value}


def _axis_cells() -> list[dict]:
    cells = []
    for index, (_, model, sampler, steps) in enumerate(aggregate.MAIN_CONFIGURATIONS):
        for w in (1.0, 2.0):
            cells.append({
                "cell_id": make_cell_id(model, sampler, steps, w, 0), "model": model, "sampler": sampler, "steps": steps,
                "w": w, "valid": True, "tstr": {"accuracy": 0.9}, "trts": {"accuracy": 0.9},
                "features": {"fd": 10.0 + index, "prdc": _prdc(0.5)},
            })
    return cells


def _isolate(tmp_path, monkeypatch) -> None:
    for name, sub in (("ROBUSTNESS_DIR", "robustness"), ("ROBUSTNESS_REFERENCE_DIR", "robustness/reference"),
                      ("TABLES_DIR", "tables"), ("ABLATION_CELLS_DIR", "ablation"), ("ARCHIVE_CELLS_DIR", "archive")):
        monkeypatch.setattr(aggregate, name, tmp_path / sub)


def test_same_and_reversed_orders_get_the_right_verdicts(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    cells = _axis_cells()
    for cell in cells:
        write_json(tmp_path / "robustness" / "judge" / f"{cell['cell_id']}.json",
                   {"cell_id": cell["cell_id"], "features": cell["features"], "trts": cell["trts"]})
        reversed_fd = 100.0 - cell["features"]["fd"]
        write_json(tmp_path / "robustness" / "pixel_pca" / f"{cell['cell_id']}.json",
                   {"cell_id": cell["cell_id"], "features": {"fd": reversed_fd, "prdc": _prdc(0.5)}, "trts": None})

    claims = aggregate.robustness_claims(cells)
    assert claims["judge"]["tau_axis"][2.0] == 1.0 and claims["pixel_pca"]["tau_axis"][2.0] == -1.0
    assert claims["judge_s1"]["n_records"] == 0 and claims["judge_s1"]["tau_axis"][2.0] is None

    md_path, csv_path = aggregate.write_robustness_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    claim_1 = text.split("## 主張 1")[1].split("## 主張 2")[0]
    assert "| `judge` | 10／11／12／13／14 | +1.00 | 同序 |" in claim_1
    assert "| `pixel_pca` | 90／89／88／87／86 | -1.00 | 不同序 |" in claim_1
    assert "比對 10 格，超出容差 0 格" in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    tau_rows = {(r["space"], r["item"]): r for r in rows if r["claim"] == "axis_fd" and r["metric"] == "kendall_tau_b"}
    assert float(tau_rows[("pixel_pca", "w2")]["value"]) == -1.0 and tau_rows[("pixel_pca", "w2")]["verdict"] == "不同序"


def test_the_index_section_renders_the_table_or_says_it_is_missing(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    assert "尚未產生" in "".join(aggregate.robustness_section())
    aggregate.write_robustness_tables([])
    html = "".join(aggregate.robustness_section())
    assert "<h2>特徵空間的穩健性（Phase 9）</h2>" in html and "主張 5" in html
