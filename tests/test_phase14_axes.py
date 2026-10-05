# Phase 14：軸向 B 與 D 在新協定下（plan.md §5 Phase 14、§6）。
"""這一組測試守的是「只往後擴充，不動前面」。

主資料集的矩陣從 Phase 13 的基準 12 格開始，Phase 14 把 Flow Matching（軸向 B）與 DiT（軸向 D）各 12 格接在後面。
那 12 格已經評估過、有 JSON，`run_matrix.py` 靠 id 跳過它們：擴充時若改了它們的 id 或順序，已經花掉的 GPU-小時會被
當成缺格重跑，或者新的 id 安靜地撞上舊的 JSON。所以這裡釘住：前 12 格一字不變、新的 24 格是哪些、Euler-1000 的 NFE、
主表裡這六列與矩陣一致（Phase 15 之後主表共十列），以及重現腳本訓練的正是矩陣用到的配方。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from conftest import load_script
from genlab.config import DATASET_ENV, DATASET_MARKER, cifar10_profile, get_profile
from genlab.matrix import TRAIN_SEEDS, build_cifar10_primary_matrix, build_cifar10_study_matrix, build_matrix

ROOT = Path(__file__).resolve().parents[1]

# Phase 13 的 12 個 id，照它們在矩陣裡的位置（先 DDIM-50 再祖先 1000，w 由小到大，種子 0／1／2）
PHASE13_IDS = [
    f"ddpm_unet_pixel-{sampler}{steps}-w{w}-s{seed}"
    for sampler, steps in (("ddim", 50), ("ancestral", 1000))
    for w in ("1.0", "2.0")
    for seed in TRAIN_SEEDS
]


@pytest.fixture()
def primary_dir(tmp_path, monkeypatch):
    marker = {"dataset": "cifar10", "study": "primary", "budget_multiplier": 4, "ae_z_channels": 12}
    (tmp_path / DATASET_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def test_the_first_twelve_cells_are_phase13s_in_the_same_order(primary_dir) -> None:
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)
    assert [c.cell_id for c in cells[:12]] == PHASE13_IDS


def test_phase14_appends_axes_b_and_d_with_both_protocol_samplers(primary_dir) -> None:
    """§6 的 Phase 14 表：兩個模型 × 各自的兩個協定取樣器 × w ∈ {1, w_main} × 三個種子。

    Phase 15 把軸向 C 與兩個家族接在後面（總數由 `test_phase15_families.py` 釘住），這裡看的是前 36 格。
    """
    cells = build_cifar10_primary_matrix(get_profile(False).evaluation)[:36]
    assert build_matrix(get_profile(False).evaluation)[:36] == cells
    assert len({c.cell_id for c in cells}) == 36
    added = cells[12:]
    assert {(c.model, c.sampler, c.steps) for c in added} == {
        ("fm_unet_pixel", "euler", 50), ("fm_unet_pixel", "euler", 1000),
        ("ddpm_dit_pixel", "ddim", 50), ("ddpm_dit_pixel", "ancestral", 1000),
    }
    assert {c.w for c in added} == {1.0, 2.0} and {c.train_seed for c in added} == set(TRAIN_SEEDS)
    assert {c.axis for c in added if c.model == "fm_unet_pixel"} == {"B"}
    assert {c.axis for c in added if c.model == "ddpm_dit_pixel"} == {"D"}


def test_euler1000_costs_one_or_two_thousand_network_calls(primary_dir) -> None:
    """Flow Matching 的 1000 步取樣器：w = 1 省掉無條件那一次前向（§4.2），w = 2 是兩倍。"""
    by_id = {c.cell_id: c for c in build_cifar10_primary_matrix(get_profile(False).evaluation)}
    assert by_id["fm_unet_pixel-euler1000-w1.0-s0"].nfe == 1000
    assert by_id["fm_unet_pixel-euler1000-w2.0-s0"].nfe == 2000


def test_only_the_euler1000_ids_are_new_to_cifar10(primary_dir) -> None:
    """其餘的 id（Phase 15 加的 18 個也是）都在 Phase 12 的研究矩陣裡（預算與 judge 不同，所以主資料集自成一個目錄）；Euler-1000 是新的。

    這句話說的是 Phase 13 到 16 的 156 格；Phase 17 往後接的格位（Heun、組合配方）本來就不在 Phase 12 的版面裡。
    """
    primary = {c.cell_id for c in build_cifar10_primary_matrix(get_profile(False).evaluation)[:156]}
    study = {c.cell_id for c in build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation)}
    assert primary - study == {f"fm_unet_pixel-euler1000-w{w}-s{s}" for w in ("1.0", "2.0") for s in TRAIN_SEEDS}


def test_the_main_table_has_two_rows_for_each_configuration_of_the_matrix() -> None:
    """基準、B、D 各兩列、1000 步在前；Phase 15 把軸向 C 的兩列插在 B 與 D 之間，這六列彼此的順序不變。"""
    aggregate = load_script("aggregate")
    rows = aggregate.CIFAR10_PRIMARY_ROWS
    phase14_models = ("ddpm_unet_pixel", "fm_unet_pixel", "ddpm_dit_pixel")
    assert [label for label, model, *_ in rows if model in phase14_models] == [
        "baseline: ancestral1000", "A: ddim50", "B: euler1000", "B: euler50", "D: DiT ancestral1000", "D: DiT ddim50",
    ]
    # 主表的列對的是 Phase 13–15 那 54 格；Phase 16 的網格（其他步數、gmm、C-link）不進主表
    matrix = build_cifar10_primary_matrix(cifar10_profile(4, 12).evaluation)[:54]
    assert {(model, sampler, steps) for _, model, sampler, steps in rows} == {(c.model, c.sampler, c.steps) for c in matrix}


def test_reproduce_trains_exactly_the_recipes_of_the_matrix() -> None:
    """`reproduce.sh` 的 PRIMARY_RUNS 就是矩陣用到、而且有自己網路的模型，順序與矩陣相同（每一行是「模型 摘要目錄」）。

    Phase 16 的 C-link（`ae_prior_latent`）沒有自己的網路，它讀 `ae` 階段的自編碼器，所以不在訓練清單裡。
    """
    from genlab import registry

    text = (ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")
    block = re.search(r"^PRIMARY_RUNS=\(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL).group(1)
    listed = [line.strip().strip('"').split()[0] for line in block.splitlines() if line.strip()]
    matrix = build_cifar10_primary_matrix(cifar10_profile(4, 12).evaluation)
    trained = [name for name in dict.fromkeys(c.model for c in matrix) if registry.spec(name).family != "ae_prior"]
    assert listed == trained
