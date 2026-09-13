# aggregate.py 在 Phase 6 定案時補上的兩件事（plan.md §5 Phase 6 任務 5、§4.10）：
# 對三個種子的聚合，以及 epoch 時間的警告。
"""三個種子到齊之後，圖上的每一點都必須是種子的平均，而不是「最後讀到的那一格」。

Phase 2 只有一個種子，F2 以 `{steps: cell}` 收集步數家族沒有問題；矩陣跑完後同一個步數
有三格，dict 會讓最後一個種子蓋掉前兩個，而祖先取樣的參考線又取第一格——同一張圖裡混著
兩個種子，而圖本身看不出來。這裡用差距很大的假格位直接驗證聚合函數的回傳值。

epoch 時間的警告（§4.10）沒有圖，只有一行輸出：一個慢很多的 epoch 通常是同時段有別的負載，
它會進 `train_seconds` 而且不會自己現形。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import load_script
from genlab.utils import write_json

aggregate = load_script("aggregate")
ROOT = Path(__file__).resolve().parent.parent


def _cell(model: str, sampler: str, steps: int, w: float, seed: int, tstr: float, fd: float) -> dict:
    return {
        "model": model, "sampler": sampler, "steps": steps, "w": w, "train_seed": seed,
        "valid": True,
        "tstr": {"accuracy": tstr},
        "features": {"fd": fd},
        "efficiency": {"gflops_forward": 2.0, "nfe": steps * 2},
    }


def _step_family() -> list[dict]:
    cells = []
    for steps, base in [(10, 0.90), (50, 0.95)]:
        for seed in range(3):
            # 三個種子差得很開，「取到哪一格」與「取平均」一眼可分。
            cells.append(_cell("ddpm_unet_pixel", "ddim", steps, 2.0, seed,
                               base + 0.01 * seed, 10.0 * (seed + 1)))
    for seed in range(3):
        cells.append(_cell("ddpm_unet_pixel", "ancestral", 1000, 2.0, seed,
                           0.97 + 0.01 * seed, 5.0 * (seed + 1)))
    return cells


def test_family_curve_averages_the_seeds_per_step() -> None:
    curve = aggregate.family_curve(_step_family(), "ddpm_unet_pixel", "ddim", 2.0, "tstr.accuracy")
    assert [steps for steps, _, _ in curve] == [10, 50]
    assert curve[0][1] == pytest.approx(0.91)
    assert curve[1][1] == pytest.approx(0.96)
    assert curve[0][2] == pytest.approx(0.01)


def test_family_curve_ignores_other_w_and_has_no_std_for_one_seed() -> None:
    cells = _step_family() + [_cell("ddpm_unet_pixel", "ddim", 10, 8.0, 0, 0.5, 99.0)]
    curve = aggregate.family_curve(cells, "ddpm_unet_pixel", "ddim", 2.0, "features.fd")
    assert curve[0][1] == pytest.approx(20.0)
    # 一個種子時標準差是 None 而不是 0（與 mean_std 同一個約定）。
    assert aggregate.family_curve(cells, "ddpm_unet_pixel", "ddim", 8.0, "features.fd") == [
        (10, 99.0, None)
    ]


def test_ancestral_reference_is_the_seed_mean_not_the_first_cell() -> None:
    reference = aggregate.family_curve(
        _step_family(), "ddpm_unet_pixel", "ancestral", 2.0, "features.fd"
    )
    assert reference == [(1000, pytest.approx(10.0), pytest.approx(5.0))]


def test_configuration_points_gives_one_point_per_configuration() -> None:
    points = aggregate.configuration_points(_step_family(), 2.0)
    assert set(points) == {
        ("ddpm_unet_pixel", "ddim", 10),
        ("ddpm_unet_pixel", "ddim", 50),
        ("ddpm_unet_pixel", "ancestral", 1000),
    }
    assert all(len(group) == 3 for group in points.values())
    assert aggregate.configuration_points(_step_family(), 8.0) == {}


def test_main_table_csv_header_uses_section_4_8_identifiers(tmp_path, monkeypatch) -> None:
    """CSV 的欄名是識別字，不是顯示標題（§2.2 第 2 條、§4.8）。

    `.md` 可以寫「訓練秒數」，`.csv` 是給程式讀的：一個中文欄名或一個大寫的 `FD_mean`
    等於要下游自己再對一次名字。`all_cells.csv` 用的是 `fd`，主表不能是第二種拼法。
    """
    monkeypatch.setattr(aggregate, "TABLES_DIR", tmp_path)
    path = aggregate.write_main_table_csv([], 2.0)
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[:6] == ["label", "model", "sampler", "steps", "w", "n_seeds"]
    assert all(name.isascii() and name == name.lower() for name in header), header
    assert {"fd_mean", "fd_std", "params", "gflops_per_image", "train_seconds"} <= set(header)


def test_slow_epoch_warning_fires_only_above_the_ratio(tmp_path, monkeypatch) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    # 1.2 倍不警告、2.0 倍警告；只有一個 epoch 的紀錄沒有中位數可比，略過。
    write_json(train_dir / "flat_s0.json", {"model": "flat", "epoch_seconds": [10.0] * 9 + [12.0]})
    write_json(train_dir / "slow_s0.json", {"model": "slow", "epoch_seconds": [10.0] * 9 + [20.0]})
    write_json(train_dir / "short_s0.json", {"model": "short", "epoch_seconds": [10.0]})
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", train_dir)
    warnings = aggregate.slow_epoch_warnings()
    assert len(warnings) == 1
    assert "slow_s0.json" in warnings[0] and "2.00" in warnings[0]


def test_readme_blocks_are_rewritten_between_markers_only(tmp_path, monkeypatch) -> None:
    """README 的結果數字只能由 aggregate.py 從 results/ 產生（§2.2 第 10 條）。

    標記之間整段換掉，標記之外一個字都不動；沒有標記的檔案不碰。
    """
    monkeypatch.setattr(aggregate, "TRAIN_RESULTS_DIR", tmp_path / "train")
    monkeypatch.setattr(aggregate, "REFERENCE_DIR", tmp_path / "reference")
    readme = tmp_path / "README.md"
    readme.write_text(
        "前言\n<!-- aggregate:main-table -->\n舊表\n<!-- /aggregate:main-table -->\n中段\n"
        "<!-- aggregate:measured-time -->\n舊時間\n<!-- /aggregate:measured-time -->\n結尾\n",
        encoding="utf-8",
    )
    assert aggregate.write_readme_blocks([], 2.0, readme) == 2
    text = readme.read_text(encoding="utf-8")
    assert "舊表" not in text and "舊時間" not in text
    assert text.startswith("前言\n") and "\n中段\n" in text and text.rstrip().endswith("結尾")
    assert "| 設定 |" in text and "GPU-小時" in text
    plain = tmp_path / "plain.md"
    plain.write_text("沒有標記\n", encoding="utf-8")
    assert aggregate.write_readme_blocks([], 2.0, plain) == 0
    assert plain.read_text(encoding="utf-8") == "沒有標記\n"


def test_repo_readme_main_table_is_the_generated_one() -> None:
    """倉庫裡 README 的主表必須與 results/tables/main_table.md 逐字相同。

    數字改了而沒重跑 scripts/aggregate.py，這條就會紅——那正是 §2.2 第 10 條要擋的事。
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = (ROOT / "results" / "tables" / "main_table.md").read_text(encoding="utf-8").splitlines()
    start = readme.index("<!-- aggregate:main-table -->") + len("<!-- aggregate:main-table -->")
    end = readme.index("<!-- /aggregate:main-table -->")
    block = readme[start:end].strip().splitlines()
    assert block == table[2:], "README 的主表區塊與 main_table.md 不一致，請重跑 scripts/aggregate.py"
