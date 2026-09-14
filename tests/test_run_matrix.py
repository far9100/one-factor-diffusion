# 矩陣執行器的測試（plan.md §3.4、§5 Phase 6 任務 1）。
"""這支腳本要在無人看管的情況下連續跑幾十個小時，所以它的每一個判斷都必須是**保守**的。

§5 Phase 6 任務 1 指定的三條測試（當時恰好 108 格，現在是 153 格；id 唯一、每個 id 都解析得回去）
在 Phase 0 就寫在 `tests/test_matrix.py` 了——那三條是 `matrix.py` 的性質，不是執行器的。
這裡測的是執行器自己的三個判斷，每一個錯了都會安靜地毀掉一次幾十小時的執行：

- **什麼算完成。** 判準只能是檔案系統上的事實。判寬了會跳過沒跑的格位，
  而 `--missing` 是驗收條件（它必須什麼都不印），於是缺口會被自己的盤點工具蓋掉。
- **無效的格位算不算缺口。** §4.8 說 `aggregate.py` 把 `valid: false` 排除在每張表之外，
  所以它與「還沒跑」在盤點上是同一件事。漏掉的話矩陣看起來完整、表格卻少一格。
- **絕不覆寫。** §3.4 明說沒有 overwrite 模式。跑第二次時對已完成的格位再跑一次，
  等於用新的 `git_commit` 覆寫掉舊的結果，而 §2.4 第 3 條要求重算前先在一個
  說明理由的 commit 裡刪除。
"""

from __future__ import annotations

import json

import pytest

from conftest import load_script
from genlab.config import default_profile
from genlab.matrix import Cell, build_matrix

run_matrix = load_script("run_matrix")


def _write_cell_json(directory, cell: Cell, *, valid: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{cell.cell_id}.json").write_text(
        json.dumps({"cell_id": cell.cell_id, "valid": valid}), encoding="utf-8"
    )


class _FakeSubprocess:
    """只暴露 `run` 的替身。

    **不能**用 `monkeypatch.setattr(run_matrix.subprocess, "run", ...)`：那個 `subprocess`
    就是全域的模組物件，改它等於把整個行程裡所有人的 `subprocess.run` 都換掉——
    包括 `utils.git_commit()` 在 `generated_is_stale` 裡呼叫的那一個，
    於是假的 runner 會收到 git 的 argv 而爆掉。換掉 run_matrix 命名空間裡的**名字**
    才是正確的作用域。
    """

    def __init__(self, handler) -> None:
        self.run = handler


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """把執行器碰得到的每一個檔案系統依賴都指到暫存目錄。

    生成集合的根也要隔離：`status()` 會去看 `generated/{cell_id}.pt` 在不在，
    而那個目錄在矩陣執行時是活的——不隔離的話，測試的結果取決於此刻剛好跑到第幾格。
    """
    import genlab.generate as generate_module
    from genlab import registry

    monkeypatch.setattr(run_matrix, "CELLS_DIR", tmp_path / "cells")
    monkeypatch.setattr(run_matrix, "ABLATION_CELLS_DIR", tmp_path / "ablation")
    # checkpoint 的位置由登錄表回答（`registry.checkpoint_path`），所以要改的是登錄表看的目錄
    monkeypatch.setattr(registry, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(generate_module, "GENERATED_DIR", tmp_path / "generated")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "generated").mkdir()
    return tmp_path


# --------------------------------------------------------------------------------------
# 什麼算缺口
# --------------------------------------------------------------------------------------


def test_a_cell_without_json_is_missing(isolated) -> None:
    cell = build_matrix()[0]
    assert run_matrix.is_missing(run_matrix.status(cell, smoke=False))


def test_a_valid_cell_is_not_missing(isolated) -> None:
    cell = build_matrix()[0]
    _write_cell_json(isolated / "cells", cell, valid=True)
    assert not run_matrix.is_missing(run_matrix.status(cell, smoke=False))


def test_an_invalid_cell_counts_as_missing(isolated) -> None:
    """§4.8：`valid: false` 的格位被 `aggregate.py` 排除在每張表之外。

    漏掉這一條的話 `--missing` 會說矩陣完整，而主表少一格——兩份輸出互相矛盾，
    但兩份看起來都正常。
    """
    cell = build_matrix()[0]
    _write_cell_json(isolated / "cells", cell, valid=False)
    row = run_matrix.status(cell, smoke=False)
    assert row["done"] and row["valid"] is False
    assert run_matrix.is_missing(row)


def test_a_corrupt_json_counts_as_missing(isolated) -> None:
    # 讀不動的 JSON 不能被當成完成：那正是被中斷的寫入會留下的東西。
    cell = build_matrix()[0]
    (isolated / "cells").mkdir(parents=True)
    (isolated / "cells" / f"{cell.cell_id}.json").write_text("{ 壞掉", encoding="utf-8")
    assert run_matrix.is_missing(run_matrix.status(cell, smoke=False))


def test_missing_prints_nothing_when_every_cell_is_done(isolated, capsys) -> None:
    """§5 Phase 6 的驗收條件之一：`--missing` 什麼都不印。"""
    cells = build_matrix()[:5]
    for cell in cells:
        _write_cell_json(isolated / "cells", cell, valid=True)
    run_matrix.do_missing(cells, smoke=False)
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------------------
# 絕不覆寫
# --------------------------------------------------------------------------------------


def test_run_skips_cells_that_already_have_json(isolated, monkeypatch, capsys) -> None:
    """已完成的格位不能再跑一次（§3.4：沒有 overwrite 模式）。

    直接看有沒有生出子行程——那是唯一會覆寫結果的動作。
    """
    cells = build_matrix()[:4]
    for cell in cells[:2]:
        _write_cell_json(isolated / "cells", cell, valid=True)
    for cell in cells:
        (isolated / "checkpoints" / f"{cell.model}_s{cell.train_seed}.pt").write_bytes(b"x")

    spawned: list[str] = []

    class _Result:
        returncode = 0

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
        spawned.append(command[command.index("--cell") + 1])
        return _Result()

    monkeypatch.setattr(run_matrix, "subprocess", _FakeSubprocess(fake_run))
    assert run_matrix.do_run(cells, default_profile(), []) == 0
    assert spawned == [c.cell_id for c in cells[2:]]


def test_run_reports_a_failing_cell_without_aborting_the_batch(isolated, monkeypatch) -> None:
    """一格失敗不中止整批，但整體要以非零退出。

    中止會讓後面幾十小時的工作白白等著；靜默成功則會讓失敗淹沒在幾千行輸出裡。
    """
    cells = build_matrix()[:3]
    for cell in cells:
        (isolated / "checkpoints" / f"{cell.model}_s{cell.train_seed}.pt").write_bytes(b"x")

    seen: list[str] = []

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
        cell_id = command[command.index("--cell") + 1]
        seen.append(cell_id)
        return type("R", (), {"returncode": 1 if cell_id == cells[0].cell_id else 0})()

    monkeypatch.setattr(run_matrix, "subprocess", _FakeSubprocess(fake_run))
    assert run_matrix.do_run(cells, default_profile(), []) == 1
    assert len(seen) == 3, "第一格失敗之後其餘的仍然要跑"


def test_run_skips_cells_whose_checkpoint_is_missing(isolated, monkeypatch) -> None:
    cells = build_matrix()[:2]
    spawned: list[str] = []

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
        spawned.append(command[command.index("--cell") + 1])
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(run_matrix, "subprocess", _FakeSubprocess(fake_run))
    run_matrix.do_run(cells, default_profile(), [])
    assert spawned == [], "缺權重的格位不能交給 evaluate.py"


# --------------------------------------------------------------------------------------
# 篩選與分組
# --------------------------------------------------------------------------------------


def test_filter_is_a_glob_over_cell_ids() -> None:
    cells = build_matrix()
    assert len(run_matrix.select(cells, None)) == 153
    dit = run_matrix.select(cells, "ddpm_dit_*")
    assert len(dit) == 18 and all(c.model == "ddpm_dit_pixel" for c in dit)
    w_main = run_matrix.select(cells, "*-w2.0-s0")
    assert w_main and all(c.w == 2.0 and c.train_seed == 0 for c in w_main)


def test_families_group_by_model_and_sampler() -> None:
    """估時的單位是 (模型, 取樣器)，不是 `build_matrix` 內部那七列。

    那七列裡有兩對共用同一組權重與同一個取樣器（ddim 的 w 掃描與步數掃描、
    euler 同理），速率也因此相同；分成七組會把同一個速率量兩次。
    """
    grouped = run_matrix.families(build_matrix())
    assert set(grouped) == {
        ("ddpm_unet_pixel", "ancestral"),
        ("ddpm_unet_pixel", "ddim"),
        ("fm_unet_pixel", "euler"),
        ("ddpm_unet_latent", "ancestral"),
        ("ddpm_dit_pixel", "ancestral"),
        # Phase 8
        ("cvae_bern_pixel", "prior"),
        ("cvae_bern_pixel", "gmm"),
        ("cgan_sn_pixel", "direct"),
        ("cgan_mlp2014_pixel", "direct"),
        ("ae_prior_latent", "prior"),
        ("ae_prior_latent", "gauss"),
        ("ae_prior_latent", "gmm"),
    }
    assert sum(len(v) for v in grouped.values()) == 153


# --------------------------------------------------------------------------------------
# Phase 8：消融矩陣與 C-link 的權重
# --------------------------------------------------------------------------------------


def test_ablation_cells_live_in_their_own_directory(isolated, monkeypatch) -> None:
    """`--ablation` 的 JSON 寫到 `results/phase8/ablation/cells/`，而且旗標要傳給 evaluate.py。

    主矩陣與消融矩陣的格位互不重疊，但目錄也不能互看：一格消融誤寫進 `results/cells/`
    會被 `aggregate.py` 當成主矩陣的一格，而它的 id 不在 `build_matrix()` 內，只會安靜地進 `all_cells.csv`。
    """
    from genlab.matrix import build_ablation_matrix
    from genlab.utils import ABLATION_CELLS_DIR, PHASE8_DIR

    assert ABLATION_CELLS_DIR == PHASE8_DIR / "ablation" / "cells"
    cells = build_ablation_matrix()[:3]
    for cell in cells:
        (isolated / "checkpoints" / run_matrix.checkpoint_path(cell, smoke=False).name).write_bytes(b"x")
    # 消融格位的 JSON 只在消融目錄裡算數
    _write_cell_json(isolated / "cells", cells[0], valid=True)
    assert run_matrix.is_missing(run_matrix.status(cells[0], smoke=False, ablation=True))
    _write_cell_json(isolated / "ablation", cells[0], valid=True)
    assert not run_matrix.is_missing(run_matrix.status(cells[0], smoke=False, ablation=True))
    assert run_matrix.cell_json(cells[0], ablation=True).parent == isolated / "ablation"

    commands: list[list[str]] = []

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
        commands.append(list(command))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(run_matrix, "subprocess", _FakeSubprocess(fake_run))
    assert run_matrix.do_run(cells, default_profile(), [], ablation=True) == 0
    assert [c[c.index("--cell") + 1] for c in commands] == [c.cell_id for c in cells[1:]]
    assert all("--ablation" in c for c in commands)


def test_c_link_cells_share_the_autoencoder_checkpoint(isolated) -> None:
    """§4.8：`ae_prior_latent` 的三個種子都對到 `ae_s0.pt`，不是 `ae_prior_latent_s{seed}.pt`。"""
    c_link = [c for c in build_matrix() if c.model == "ae_prior_latent"]
    assert len(c_link) == 9 and {c.train_seed for c in c_link} == {0, 1, 2}
    assert {run_matrix.checkpoint_path(c, smoke=False).name for c in c_link} == {"ae_s0.pt"}
    assert all(not run_matrix.status(c, smoke=False)["checkpoint"] for c in c_link)
    (isolated / "checkpoints" / "ae_s0.pt").write_bytes(b"x")
    assert all(run_matrix.status(c, smoke=False)["checkpoint"] for c in c_link)


def test_dry_run_does_not_time_density_samplers() -> None:
    """gauss／gmm 要先擬合才能取樣，估時不做擬合：直接回 None，不去載任何權重。"""
    gmm = next(c for c in build_matrix() if c.sampler == "gmm")
    assert run_matrix.time_one_batch(gmm, default_profile(), __import__("torch").device("cpu")) is None
