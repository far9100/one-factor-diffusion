# Phase 11 任務 5 的先導輸出（plan.md §4.7 第 7 項、§4.10、§3.4）：先導表、先導的檢視頁、V2 限定與重現腳本的資料集參數。
"""先導表要釘住的是「判定怎麼算」，而不是某一次的數字：數字要等 GPU 跑完才有。

1. 第一條繼續條件同時要求 2 pp 與 5 倍天花板 std，任一個 w 成立就成立；缺格位時是資料不全，不是不成立。
2. 五個方向檢查用同一組函式判定先導與 MNIST；MNIST 的五個發現在倉庫的 MNIST 表上必須全部成立，否則這組函式本身就錯了。
3. 預算探針的次序只在兩個網路都有的預算上比（Phase 11 時 DiT 沒有 4× 的網路；Phase 12 任務 3(c) 之後有，下面另有測試）。
4. 三種子研究的外推：組成是 §6 的主矩陣（E 換成先導的變體、不含 F0），速率來自先導的紀錄。
5. 在 CIFAR-10 的先導目錄裡，`aggregate.py` 只寫先導的表與頁，頁上的每個連結都指到存在的檔案；`figures.py` 只畫 V2。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import load_script
from genlab.config import DATASET_ENV, DATASET_MARKER, cifar10_profile, default_profile
from genlab.matrix import Cell, build_main_matrix, build_matrix
from genlab.utils import write_json

W_MAIN = default_profile().evaluation.w_main


@pytest.fixture()
def cifar10_dir(tmp_path, monkeypatch):
    (tmp_path / DATASET_MARKER).write_text(json.dumps({"dataset": "cifar10"}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def findings(tstr: dict, *, coverage=None, trts=None, fd=None, e=None, f=None, gap=0.001) -> dict:
    """合成的 findings：四個設定在 w = 1 與 w_main 的指標；沒給的指標用讓五個發現都成立的值。"""
    coverage = coverage or {"baseline": (0.94, 0.89), "B": (0.94, 0.86), "C": (0.95, 0.92), "D": (0.93, 0.81)}
    trts = trts or {label: (0.98, 0.999) for label in ("baseline", "B", "C", "D")}
    fd = fd or {"baseline": (3.6, 28.0), "B": (2.8, 36.8), "C": (6.2, 12.0), "D": (3.3, 64.3)}
    diffusion = {
        label: {
            w: {"tstr": tstr[label][i], "trts": trts[label][i], "fd": fd[label][i], "coverage": coverage[label][i]}
            for i, w in enumerate((1.0, W_MAIN))
        }
        for label in ("baseline", "B", "C", "D")
    }
    return {
        "diffusion": diffusion,
        "E": e or {"tstr": 0.94, "trts": 0.98, "fd": 28.6, "coverage": 0.89},
        "F": f or {"tstr": 0.979, "trts": 0.99, "fd": 5.0, "coverage": 0.90},
        "f_equivalent_w": 1.9 if gap is not None else None,
        "f_tstr_gap": gap,
    }


SATURATED = {"baseline": (0.984, 0.974), "B": (0.985, 0.970), "C": (0.981, 0.971), "D": (0.982, 0.971)}


def test_tstr_range_criterion_needs_both_thresholds_at_one_w() -> None:
    aggregate = load_script("aggregate")
    pilot = cifar10_profile().pilot
    ceiling = {"accuracy_std": 0.002}  # 0.2 pp，5 倍是 1.0 pp：2 pp 那一條比較嚴
    wide = {"baseline": (0.80, 0.70), "B": (0.78, 0.72), "C": (0.75, 0.71), "D": (0.77, 0.715)}  # w = 1 全距 5 pp、w = 2 全距 2 pp
    result = aggregate.tstr_range_criterion(findings(wide), ceiling, pilot, W_MAIN)
    assert [row["range_pp"] for row in result["per_w"]] == pytest.approx([5.0, 2.0])
    assert [row["holds"] for row in result["per_w"]] == [True, True]
    assert result["holds"] is True

    # MNIST 那種飽和的全距（0.4 pp 上下）：兩個 w 都不成立
    assert aggregate.tstr_range_criterion(findings(SATURATED), ceiling, pilot, W_MAIN)["holds"] is False

    # 全距 3 pp 過了 2 pp，但天花板 std 1 pp 的 5 倍是 5 pp：不成立
    noisy = {"baseline": (0.80, 0.80), "B": (0.77, 0.80), "C": (0.78, 0.80), "D": (0.79, 0.80)}
    result = aggregate.tstr_range_criterion(findings(noisy), {"accuracy_std": 0.01}, pilot, W_MAIN)
    assert result["per_w"][0]["range_pp"] == pytest.approx(3.0) and result["holds"] is False

    # 缺一格：那個 w 是資料不全；另一個 w 不成立時，整條是資料不全，不是不成立
    missing = findings(SATURATED)
    missing["diffusion"]["D"][1.0]["tstr"] = None
    result = aggregate.tstr_range_criterion(missing, ceiling, pilot, W_MAIN)
    assert result["per_w"][0]["holds"] is None and result["per_w"][1]["holds"] is False
    assert result["holds"] is None
    assert aggregate.tstr_range_criterion(findings(wide), None, pilot, W_MAIN)["holds"] is None


def test_direction_checks_hold_fail_and_report_missing_numbers() -> None:
    aggregate = load_script("aggregate")
    checks = aggregate.direction_checks(findings(SATURATED), W_MAIN)
    assert [check["id"] for check in checks] == ["1", "2", "3", "4", "5"]
    assert [check["holds"] for check in checks] == [True] * 5

    # 1：有一個設定銳利化之後 coverage 反而上升
    flipped = findings(SATURATED, coverage={"baseline": (0.94, 0.95), "B": (0.94, 0.86), "C": (0.95, 0.92), "D": (0.93, 0.81)})
    assert aggregate.direction_checks(flipped, W_MAIN)[0]["holds"] is False
    # 2：DiT 不再是最敏感的（B 的比值更大）
    ratios = findings(SATURATED, fd={"baseline": (3.6, 28.0), "B": (2.0, 70.0), "C": (6.2, 12.0), "D": (3.3, 64.3)})
    assert aggregate.direction_checks(ratios, W_MAIN)[1]["holds"] is False
    # 3 與 4：潛空間在 w = 1 不是最高、DiT 的 coverage 不是最低
    fd_low = findings(SATURATED, fd={"baseline": (7.0, 28.0), "B": (2.8, 36.8), "C": (6.2, 12.0), "D": (3.3, 64.3)})
    assert aggregate.direction_checks(fd_low, W_MAIN)[2]["holds"] is False
    coverage = findings(SATURATED, coverage={"baseline": (0.94, 0.80), "B": (0.94, 0.86), "C": (0.95, 0.92), "D": (0.93, 0.81)})
    assert aggregate.direction_checks(coverage, W_MAIN)[3]["holds"] is False
    # 5：F 的 TSTR 在同一個 coverage 下低於基準
    assert aggregate.direction_checks(findings(SATURATED, gap=-0.002), W_MAIN)[4]["holds"] is False
    # 5：F 的 coverage 落在兩點的曲線之外，差算不出來：其餘兩個子句成立時是資料不全
    assert aggregate.direction_checks(findings(SATURATED, gap=None), W_MAIN)[4]["holds"] is None
    # 沒有 MNIST 表：五條都是資料不全
    assert [check["holds"] for check in aggregate.direction_checks(None, W_MAIN)] == [None] * 5


def test_every_mnist_finding_holds_on_the_mnist_tables() -> None:
    """五個發現來自 MNIST 的三種子結果；同一組判定函式在倉庫的 MNIST 表上必須全部成立。"""
    aggregate = load_script("aggregate")
    mnist = aggregate.mnist_findings(default_profile().evaluation)
    assert mnist is not None
    # 讀到的是祖先取樣的基準、潛空間、DiT 列與 Euler-50 的 FM 列（plan.md §4.7 第 7 項的但書）
    assert mnist["diffusion"]["baseline"][W_MAIN]["fd"] == pytest.approx(27.99655, abs=1e-4)
    assert mnist["diffusion"]["C"][1.0]["fd"] == pytest.approx(6.23526, abs=1e-4)
    assert mnist["f_tstr_gap"] == pytest.approx(0.0035665, abs=1e-6)
    assert [check["holds"] for check in aggregate.direction_checks(mnist, W_MAIN)] == [True] * 5


def test_matched_coverage_gap_uses_the_two_point_baseline_curve() -> None:
    aggregate = load_script("aggregate")
    diffusion = findings(SATURATED)["diffusion"]  # 基準：w = 1 coverage 0.94、TSTR 0.984；w = 2 coverage 0.89、TSTR 0.974
    equivalent, gap = aggregate.matched_coverage_gap(diffusion, {"coverage": 0.915, "tstr": 0.980}, W_MAIN)
    assert equivalent == pytest.approx(1.5)
    assert gap == pytest.approx(0.980 - 0.979)
    assert aggregate.matched_coverage_gap(diffusion, {"coverage": 0.96, "tstr": 0.98}, W_MAIN) == (None, None)


def write_cell(model: str, sampler: str, steps: int, knob: str, value: float, *, tstr=0.9, trts=0.95, fd=10.0,
               coverage=0.9, rate=None, gen_seconds=None, eval_seconds=30.0, valid=True) -> Cell:
    """合成的先導格位：擴散模型給每張每 NFE 的秒數 `rate`，一次前向的給整格的 `gen_seconds`。"""
    cell = Cell.of(model, sampler, steps, knob, value, 0)
    if gen_seconds is None:
        gen_seconds = (rate or 1e-4) * cell.nfe * 10_000
    start = datetime(2026, 9, 17, tzinfo=timezone.utc)
    end = start + timedelta(seconds=gen_seconds + eval_seconds)
    write_json(Path("results/cells") / f"{cell.cell_id}.json", {
        "cell_id": cell.cell_id, "model": model, "axis": cell.axis, "sampler": sampler, "steps": steps, "w": cell.w,
        "train_seed": 0, "valid": valid,
        "metadata": {"start_timestamp": start.isoformat(), "end_timestamp": end.isoformat()},
        "generation": {"generation_seconds": gen_seconds, "nonfinite_count": 0, "max_abs": 1.0},
        "tstr": {"accuracy": tstr}, "trts": {"accuracy": trts},
        "features": {"fd": fd, "prdc": {"density": 1.0, "coverage": coverage}},
        "memorization": {"mem_rate": 0.01},
        "efficiency": {"params": 1000, "gflops_forward": 1.0, "nfe": cell.nfe, "train_seconds": 100.0,
                       "gen_seconds": gen_seconds, "gen_seconds_per_image": gen_seconds / 10_000},
    })
    return cell


RATES = {"ddpm_unet_pixel": 2e-4, "fm_unet_pixel": 3e-4, "ddpm_unet_latent": 5e-5, "ddpm_dit_pixel": 4e-4}
ONE_SHOT_SECONDS = {("cvae_bern_pixel_sigma", "prior"): 0.5, ("cvae_bern_pixel_sigma", "gmm"): 4.0,
                    ("cgan_sn_pixel", "direct"): 1.0, ("ae_prior_latent", "prior"): 0.4,
                    ("ae_prior_latent", "gauss"): 2.0, ("ae_prior_latent", "gmm"): 6.0}
TRAIN_SECONDS = {"ddpm_unet_pixel": 2000.0, "fm_unet_pixel": 2100.0, "ddpm_unet_latent": 700.0,
                 "ddpm_dit_pixel": 3000.0, "cvae_bern_pixel_sigma": 90.0, "cgan_sn_pixel": 450.0}


def write_pilot_records(*, probe_tstr: dict | None = None) -> list[Cell]:
    """一個完整的合成先導：矩陣的 22 格（20 格加 DiT 4× 探針兩格）、訓練摘要、自編碼器與 judge。預算探針的網路讀 `ddpm_unet_pixel` 的速率以外的秒數不重要。"""
    from genlab import registry

    samplers = {"ddpm_unet_pixel": "ddim", "fm_unet_pixel": "euler", "ddpm_unet_latent": "ddim", "ddpm_dit_pixel": "ddim"}
    # 四個擴散設定的 TSTR 全距 5 pp，天花板 std 0.3 pp：第一條繼續條件算得出來而且成立
    default_tstr = {"ddpm_unet_pixel": 0.80, "fm_unet_pixel": 0.77, "ddpm_unet_latent": 0.75, "ddpm_dit_pixel": 0.78}
    probe_tstr = probe_tstr or {}
    cells = []
    for cell in build_matrix(cifar10_profile().evaluation):
        if cell.sampler in ("ddim", "euler"):
            base = cell.model.rsplit("_b", 1)[0] if cell.model.endswith(("_b2", "_b4")) else cell.model
            tstr = probe_tstr.get((cell.model, cell.w), default_tstr[base])
            cells.append(write_cell(cell.model, samplers[base], cell.steps, "w", cell.w, rate=RATES[base], tstr=tstr))
        else:
            cells.append(write_cell(cell.model, cell.sampler, 1, cell.knob, cell.value,
                                    gen_seconds=ONE_SHOT_SECONDS[(cell.model, cell.sampler)]))
    for name, seconds in TRAIN_SECONDS.items():
        write_json(registry.train_summary_path(name, 0), {"model": name, "train_seed": 0, "epochs": 48, "total_seconds": seconds})
    for name, seconds in (("ddpm_unet_pixel_b2", 4000.0), ("ddpm_unet_pixel_b4", 8000.0),
                          ("ddpm_dit_pixel_b2", 6000.0), ("ddpm_dit_pixel_b4", 12000.0)):
        epochs = 96 if name.endswith("_b2") else 192
        write_json(registry.train_summary_path(name, 0), {"model": name, "train_seed": 0, "epochs": epochs, "total_seconds": seconds})
    write_json(Path("results/train/ae_s0.json"), {"kind": "autoencoder", "ae_train_seconds": 300.0,
                                                  "gate": {"tstr_gap_pp": 0.8, "judge_gap_pp": 1.2, "thresholds_pp": {"tstr": 1.0, "judge": 0.5}}})
    write_json(Path("results/reference/judge.json"), {"kind": "judge", "test_accuracy": 0.86, "train_seconds": 60.0})
    write_json(Path("results/reference/real_ceiling.json"), {"kind": "real_ceiling", "accuracy_mean": 0.80, "accuracy_std": 0.003,
                                                             "real_vs_real": {"n_per_side": 10000, "fd": 2.0}})
    return cells


def test_study_extrapolation_prices_the_main_matrix_at_the_pilot_rates(cifar10_dir) -> None:
    aggregate = load_script("aggregate")
    write_pilot_records()
    profile = cifar10_profile()
    result = aggregate.study_extrapolation(aggregate.load_cells(), profile)
    assert result["missing"] == []

    study = [cell for cell in build_main_matrix(profile.evaluation) if cell.model != "cgan_mlp2014_pixel"]
    assert result["cells"] == len(study) == 150
    assert [result["groups"][name]["cells"] for name in ("ancestral", "ddim_euler", "one_shot")] == [54, 54, 42]
    rename = {"cvae_bern_pixel": "cvae_bern_pixel_sigma"}
    generation = sum(
        10_000 * cell.nfe * RATES[cell.model] if cell.sampler in ("ancestral", "ddim", "euler")
        else ONE_SHOT_SECONDS[(rename.get(cell.model, cell.model), cell.sampler)]
        for cell in study
    )
    assert result["generation_seconds"] == pytest.approx(generation)
    assert result["evaluation_seconds"] == pytest.approx(30.0)
    for m in (1, 2, 4):
        expected = m * 3 * sum(TRAIN_SECONDS.values()) + 300.0 + 60.0 + generation + 150 * 30.0
        assert result["budgets"][m]["total_seconds"] == pytest.approx(expected)


def test_study_extrapolation_names_what_is_missing(cifar10_dir) -> None:
    aggregate = load_script("aggregate")
    write_cell("ddpm_unet_pixel", "ddim", 50, "w", 1.0, rate=1e-4)
    result = aggregate.study_extrapolation(aggregate.load_cells(), cifar10_profile())
    assert result["budgets"][1]["total_seconds"] is None
    assert "fm_unet_pixel 的生成速率" in result["missing"] and "每格的評估秒數" in result["missing"]
    assert "ddpm_unet_pixel 的訓練秒數" in result["missing"]


def test_budget_probe_compares_the_order_only_at_budgets_both_networks_have(cifar10_dir) -> None:
    aggregate = load_script("aggregate")
    # w = 1：基準 1× 0.80、DiT 1× 0.82（DiT 較好）；2× 基準 0.84、DiT 0.83（基準較好）：TSTR 的次序改變
    write_pilot_records(probe_tstr={
        ("ddpm_unet_pixel", 1.0): 0.80, ("ddpm_dit_pixel", 1.0): 0.82,
        ("ddpm_unet_pixel_b2", 1.0): 0.84, ("ddpm_dit_pixel_b2", 1.0): 0.83,
    })
    probe = aggregate.budget_probe(aggregate.load_cells(), cifar10_profile())
    assert [(n["model"], n["multiplier"]) for n in probe["networks"]] == [
        ("ddpm_unet_pixel", 1), ("ddpm_unet_pixel_b2", 2), ("ddpm_unet_pixel_b4", 4),
        ("ddpm_dit_pixel", 1), ("ddpm_dit_pixel_b2", 2), ("ddpm_dit_pixel_b4", 4),
    ]
    assert probe["multipliers"] == [1, 2, 4]
    tstr_w1 = next(o for o in probe["orders"] if o["w"] == 1.0 and o["metric"] == "tstr")
    # Phase 12 任務 3(c) 之後 DiT 也有 4×，三個預算都比得了；先導的 1× 是 DiT 較好，2× 與 4× 換成基準
    assert tstr_w1["by_budget"] == {1: "D", 2: "baseline", 4: "baseline"}
    assert tstr_w1["changes"] is True and probe["order_changes"] is True
    fd_w1 = next(o for o in probe["orders"] if o["w"] == 1.0 and o["metric"] == "fd")
    assert fd_w1["by_budget"][1] == "tie" and fd_w1["changes"] is False


def test_pilot_aggregate_writes_only_the_pilot_outputs_and_every_link_resolves(cifar10_dir) -> None:
    aggregate = load_script("aggregate")
    cells = write_pilot_records()
    for cell in cells[:5]:  # 先有幾格的 V2
        path = Path("figures/cells") / f"{cell.cell_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert aggregate.pilot_main(False) == 0

    tables = sorted(p.name for p in Path("results/tables").iterdir())
    assert tables == ["pilot.csv", "pilot.md"]
    assert sorted(p.name for p in Path("figures").iterdir() if p.is_file()) == ["index.html"]
    text = Path("results/tables/pilot.md").read_text(encoding="utf-8")
    for heading in ("## 參考值與閘門", "## 先導格位", "## 預算探針", "## 繼續條件", "## 方向檢查", "## 三種子研究的 GPU-小時外推"):
        assert heading in text
    assert "| (i) |" in text and "| (ii) |" in text and "| (iii) |" in text
    csv_text = Path("results/tables/pilot.csv").read_text(encoding="utf-8")
    assert csv_text.startswith("section,item,budget,w,metric,value,threshold,verdict")
    assert csv_text.count("\ncell,") == len(build_matrix(cifar10_profile().evaluation)) * 7  # 每格一列狀態加六個指標
    assert "criterion,i,,,holds,,,holds" in csv_text  # 合成的全距 5 pp、天花板 std 0.3 pp
    page = Path("figures/index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    assert len(links) == 5
    assert all((Path("figures") / link).exists() for link in links)


def test_figures_draw_only_v2_in_a_cifar10_directory(cifar10_dir) -> None:
    figures = load_script("figures")
    assert figures.figure_ids(None) == ["V2"]
    assert figures.figure_ids("V2") == ["V2"]
    with pytest.raises(SystemExit):
        figures.figure_ids("V4")


def test_figures_keep_every_v_figure_at_the_repository_root(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    figures = load_script("figures")
    # V13（分支交換的樣本）是 Phase 17 加的，只屬於主資料集目錄；這裡仍是 V1 到 V12 的十二張
    assert figures.figure_ids(None) == [name for name in figures.REGISTRY if name not in figures.PRIMARY_ONLY_FIGURES]
    assert len(figures.figure_ids(None)) == 12 and "V13" not in figures.figure_ids(None)
    assert figures.figure_ids("V4") == ["V4"]
