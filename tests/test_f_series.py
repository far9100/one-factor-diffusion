# aggregate.py 的 F1–F5、F7、F8（plan.md §4.10）：Phase 9 任務 9 補上的產生器測試。
"""F6、F9、F10 在 Phase 8 就有測試，其餘七張 F 圖在測試裡零引用：它們只在 `aggregate.py` 真的跑過完整的 `results/` 時
才被執行，一個欄位名改錯要到下一次重跑才會現形。這裡用一組合成的格位把每張圖跑一次，確認它畫得出來、檔案落在
`FIGURES_DIR` 底下、紀錄帶著自己的 id 與以 id 開頭的圖說；缺輸入時回 None 而不是崩掉。
"""

from __future__ import annotations

import pytest

from conftest import load_script
from genlab.matrix import make_cell_id
from genlab.utils import write_json

aggregate = load_script("aggregate")
F_IDS = ["F1", "F2", "F3", "F4", "F5", "F7", "F8"]


def _confusion(accuracy: float) -> list[list[int]]:
    right = int(round(100 * accuracy))
    return [[right if i == j else (100 - right) // 9 for j in range(10)] for i in range(10)]


def _cell(model: str, sampler: str, steps: int, w: float, seed: int, *, offset: float) -> dict:
    accuracy = 0.95 - offset
    return {
        "cell_id": make_cell_id(model, sampler, steps, w, seed),
        "model": model, "sampler": sampler, "steps": steps, "w": w, "train_seed": seed, "valid": True,
        "tstr": {"accuracy": accuracy, "train_accuracy": accuracy + 0.02, "per_class": [accuracy] * 10,
                 "confusion": _confusion(accuracy)},
        "trts": {"accuracy": accuracy + 0.01, "per_class": [accuracy + 0.01] * 10, "confusion": _confusion(accuracy + 0.01)},
        "features": {"fd": 10.0 + 100 * offset + seed, "prdc": {"precision": 0.8, "recall": 0.7, "density": 1.0, "coverage": 0.9 - offset}},
        "memorization": {"hist": [0] * 10 + [5] * 54, "tau": 1.3, "mem_rate": 0.01, "min_dist": 1.0, "median_dist": 3.0},
        "efficiency": {"gflops_forward": 2.0, "gflops_decoder": 0.5, "nfe": steps * (2 if w != 1.0 else 1),
                       "gen_seconds_per_image": 0.001 * steps, "params": 1000},
    }


def _cells() -> list[dict]:
    cells = []
    for index, (_, model, sampler, steps) in enumerate(aggregate.MAIN_CONFIGURATIONS):
        for w in (1.0, 2.0):
            for seed in (0, 1):
                cells.append(_cell(model, sampler, steps, w, seed, offset=0.01 * index))
    # 步數家族：DDIM 與 Euler 在 w_main 的其餘步數（F2 的橫軸）
    for model, sampler in (("ddpm_unet_pixel", "ddim"), ("fm_unet_pixel", "euler")):
        for steps in (10, 20, 100):
            for seed in (0, 1):
                cells.append(_cell(model, sampler, steps, 2.0, seed, offset=0.1 / steps))
    return cells


def _references(directory) -> None:
    write_json(directory / "metric_sanity.json", {
        "fd_floor": {"500": {"mean": 20.0}, "1000": {"mean": 10.0}, "5000": {"mean": 3.0}},
        "null_hist": [1] * 64,
    })
    write_json(directory / "real_ceiling.json", {
        "accuracy_mean": 0.98, "judge_test_accuracy": 0.99,
        "real_vs_real": {"fd": 2.4, "n_per_side": 10000},
        "runs": [{"per_class": [0.98] * 10} for _ in range(3)],
    })
    write_json(directory / "judge.json", {"test_accuracy": 0.99, "test_per_class": [0.99] * 10})


@pytest.mark.parametrize("figure_id", F_IDS)
def test_f_series_generator_draws_from_synthetic_cells(figure_id, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    _references(tmp_path / "reference")
    record = getattr(aggregate, f"make_{figure_id.lower()}")(_cells())
    assert record is not None and record["figure_id"] == figure_id
    assert (tmp_path / "figures" / record["file"]).exists()
    assert record["caption"].startswith(figure_id)


@pytest.mark.parametrize("figure_id", F_IDS)
def test_f_series_generator_returns_none_without_inputs(figure_id, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")  # 沒有任何參考檔
    assert getattr(aggregate, f"make_{figure_id.lower()}")([]) is None
    assert not (tmp_path / "figures").exists() or not any((tmp_path / "figures").iterdir())


def test_build_f_series_draws_every_figure_whose_inputs_exist(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(aggregate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    _references(tmp_path / "reference")
    produced = {record["figure_id"] for record in aggregate.build_f_series(_cells())}
    assert set(F_IDS) <= produced
