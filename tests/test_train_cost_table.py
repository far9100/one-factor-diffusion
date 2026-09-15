# aggregate.py 的 Phase 10 訓練成本表與 epoch 警告（plan.md §4.7 第 5 項、§4.10）。
"""比值是記錄的中位數 epoch 除以受控短跑最快的計時 epoch，只有超過 1.15 的記錄標為整段變慢；表的 md 與 csv 由同一份列產生，
錨點那一句寫出參考值與前後的偏差；兩種警告都讀兩個矩陣的訓練摘要；README 的實測時間說明秒數是 wall-clock；檢視頁的小節。
"""

from __future__ import annotations

import csv

import pytest

from conftest import load_script
from genlab import registry
from genlab.utils import write_json

aggregate = load_script("aggregate")
BATCH = "20260915T010000Z"


def _isolate(tmp_path, monkeypatch) -> None:
    for name, sub in (
        ("TRAIN_RESULTS_DIR", "train"), ("ABLATION_TRAIN_DIR", "ablation_train"), ("TABLES_DIR", "tables"),
        ("TRAIN_COST_FLOPS_DIR", "train_cost/flops"), ("TRAIN_COST_TIMING_DIR", "train_cost/timing"),
        ("TRAIN_COST_BATCHES_DIR", "train_cost/batches"), ("REFERENCE_DIR", "reference"),
    ):
        monkeypatch.setattr(aggregate, name, tmp_path / sub)


def _records(tmp_path) -> None:
    """主模型一個種子（安靜，比值 1.05）與一個變體一個種子（整段變慢，比值 1.8875，另有一個 1.3 倍以上的慢 epoch）。"""
    write_json(tmp_path / "train_cost" / "flops" / "cvae_bern_pixel.json",
               {"recipe": "cvae_bern_pixel", "family": "vae", "gflops_per_step": 3.5, "train_flops": 3.5e9 * 18720})
    for recipe in ("cvae_bern_pixel", "cvae_bern_pixel_dz2"):
        write_json(tmp_path / "train_cost" / "timing" / f"{recipe}.json", {
            "recipe": recipe, "family": "vae", "batch_id": BATCH,
            "fastest_epoch_seconds": 2.0, "median_epoch_seconds": 2.02, "estimated_train_seconds": 80.0,
        })
    write_json(tmp_path / "train" / "cvae_bern_pixel_s0.json",
               {"model": "cvae_bern_pixel", "train_seed": 0, "total_seconds": 84.0, "epoch_seconds": [2.1, 2.1, 2.1]})
    write_json(tmp_path / "ablation_train" / "cvae_bern_pixel_dz2_s0.json",
               {"model": "cvae_bern_pixel_dz2", "train_seed": 0, "total_seconds": 150.0, "epoch_seconds": [3.7, 3.8, 3.75, 6.0]})
    write_json(tmp_path / "train_cost" / "batches" / f"{BATCH}.json", {
        "batch_id": BATCH, "passed": True, "tolerance": 0.1,
        "anchors": {"cvae_bern_pixel": {
            "reference": {"reference_epoch_seconds": 1.86, "source": "results/train/cvae_bern_pixel_s1.json"},
            "before": {"fastest_epoch_seconds": 1.9, "deviation": 0.0215}, "after": {"fastest_epoch_seconds": 1.88, "deviation": 0.0108},
        }},
        "gpu_before": {"name": "GPU", "driver_version": "1.0", "utilization.gpu": "0"},
    })


def test_the_ratio_flags_only_the_run_slowed_throughout(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    _records(tmp_path)
    rows = {row["recipe"]: row for row in aggregate.train_cost_rows()}
    assert list(rows) == list(registry.trained_recipes())
    [quiet] = rows["cvae_bern_pixel"]["runs"]
    assert quiet["ratio"] == pytest.approx(1.05) and not quiet["slowed_throughout"]
    [slowed] = rows["cvae_bern_pixel_dz2"]["runs"]
    assert slowed["ratio"] == pytest.approx(3.775 / 2.0) and slowed["slowed_throughout"]
    assert rows["ddpm_unet_pixel"]["timing"] is None and rows["ddpm_unet_pixel"]["runs"] == []


def test_the_table_writes_both_measurements_beside_the_recorded_seconds(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    _records(tmp_path)
    md_path, csv_path = aggregate.write_train_cost_tables()
    text = md_path.read_text(encoding="utf-8")
    assert "| `cvae_bern_pixel` | vae | 3.5 | 0.06552 | 2.00 | 2.02 | 80 | s0 84（1.05） |" in text
    assert "s0 150（1.89，整段變慢）" in text
    assert "整段變慢的記錄（比值 > 1.15）：`cvae_bern_pixel_dz2` s0。" in text
    assert f"批次 `{BATCH}`（錨點通過，容差 ±10 %）" in text and "批次前 1.90 秒（+2.1%）" in text
    assert "`cvae_bern_pixel_s1.json` 的中位數 epoch" in text
    assert "| `ddpm_unet_pixel` | diffusion | — | — | — | — | — | — |" in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == len(registry.trained_recipes())
    dz2 = next(row for row in table if row["recipe"] == "cvae_bern_pixel_dz2")
    assert dz2["slowed_throughout"] == "True" and float(dz2["ratio"]) == pytest.approx(1.8875)


def test_without_timing_records_the_table_says_so(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    md_path, _ = aggregate.write_train_cost_tables()
    text = md_path.read_text(encoding="utf-8")
    assert "還沒有受控短跑的紀錄" in text and "整段變慢的判定要有受控短跑的紀錄。" in text


def test_both_epoch_warnings_read_both_training_directories(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    _records(tmp_path)
    [slow_epoch] = aggregate.slow_epoch_warnings()
    assert "cvae_bern_pixel_dz2_s0.json" in slow_epoch and "第 4 個 epoch" in slow_epoch
    [throughout] = aggregate.slowed_throughout_warnings()
    assert "cvae_bern_pixel_dz2_s0.json" in throughout and "1.89 倍（整段變慢）" in throughout


def test_the_index_section_and_the_measured_time_sentence(tmp_path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    assert "尚未產生" in "".join(aggregate.train_cost_section())
    _records(tmp_path)
    aggregate.write_train_cost_tables()
    html = "".join(aggregate.train_cost_section())
    assert "<h2>訓練成本（Phase 10）</h2>" in html and "<code>cvae_bern_pixel_dz2</code>" in html
    last = aggregate.measured_time_lines([])[-1]
    assert "wall-clock" in last and "results/tables/train_cost.md" in last
