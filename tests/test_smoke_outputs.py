# Phase 9 任務 8：冒煙模式不碰追蹤中的正式輸出（plan.md §4.10 規則 6、§9 第 9 條）。
"""`figures.py --smoke` 與 `aggregate.py --smoke` 原本都寫到正式的 `figures/` 與 `results/tables/`，檔名不帶 smoke 前綴：
冒煙設定的輸出會在下一個 commit 裡悄悄取代真的結果。這裡把兩支腳本的輸出根指到暫存目錄，確認冒煙模式只寫進 smoke 子目錄、
正式的位置一個檔案都沒有多。
"""

from __future__ import annotations

import sys

from conftest import load_script


def test_figures_smoke_mode_writes_the_log_under_figures_smoke(tmp_path, monkeypatch) -> None:
    figures = load_script("figures")
    monkeypatch.setattr(figures, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(figures, "LOG_PATH", tmp_path / "figures" / "figures_log.json")
    seen: list = []

    def producer(profile, device, smoke):  # noqa: ANN001
        seen.append((figures.FIGURES_DIR, smoke))
        return []

    monkeypatch.setitem(figures.REGISTRY, "V1", (producer, "測試用的 producer"))
    monkeypatch.setattr(sys, "argv", ["figures.py", "--smoke", "--only", "V1"])
    assert figures.main() == 0
    assert seen == [(tmp_path / "figures" / "smoke", True)]
    assert (tmp_path / "figures" / "smoke" / "figures_log.json").exists()
    assert not (tmp_path / "figures" / "figures_log.json").exists()


def test_aggregate_smoke_mode_writes_tables_and_index_under_smoke(tmp_path, monkeypatch) -> None:
    aggregate = load_script("aggregate")
    for name in (
        "CELLS_DIR", "ABLATION_CELLS_DIR", "ABLATION_TRAIN_DIR", "ARCHIVE_CELLS_DIR", "ARCHIVE_LIKELIHOOD_DIR",
        "SUPERSEDED_LAMBDA_DIR", "VAE_LIKELIHOOD_DIR", "TRAIN_RESULTS_DIR", "REFERENCE_DIR",
        "ROBUSTNESS_DIR", "ROBUSTNESS_REFERENCE_DIR",
    ):
        monkeypatch.setattr(aggregate, name, tmp_path / "results" / name.lower())
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "INDEX_PATH", tmp_path / "figures" / "index.html")
    monkeypatch.setattr(sys, "argv", ["aggregate.py", "--smoke"])
    assert aggregate.main() == 0
    assert (tmp_path / "tables" / "smoke" / "main_table.md").exists()
    assert (tmp_path / "tables" / "smoke" / "robustness.md").exists()
    assert (tmp_path / "figures" / "smoke" / "index.html").exists()
    assert not (tmp_path / "tables" / "main_table.md").exists()
    assert not (tmp_path / "figures" / "index.html").exists()
