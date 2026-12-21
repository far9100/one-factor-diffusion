# Phase 18 的 B：潛空間 DiT 的兩個對照——預算探針與 patch 2（plan.md §4.7 第 10 項 (b)、§4.8、§6）。
"""這一組測試守四件事。

一、**變體建出來的是它說的那個網路**。三個名字的基底是潛空間的配方，其中兩個的基底是 Phase 17 的組合配方；登錄表對這種變體
不能報錯，也不能把 patch 重設成 1。patch 1 的潛空間 DiT 與像素 DiT 每一個權重的形狀都相同，所以這裡檢查的是
形狀設定、token 數與參數量，不只是權重載不載得進去。

二、**預算探針沒有「從頭訓練」這條路**。它接著別的網路的續跑點訓練；接不上就要停下來，而不是安靜地用自己的種子從頭跑
384 個 epoch、得到一個檔名像探針的新網路。

三、**預算檢查逐格問登錄表**。探針的格位記的是兩倍的 epoch 數，那是它們該有的；記成 192 的探針或記成 384 的一般格位
仍然要被擋下。

四、判讀準則照 plan.md 寫的算，表與圖只在主資料集目錄出現，早先各期的清單與表不變。
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest
import torch

from conftest import load_script
from genlab import registry
from genlab.config import cifar10_primary_profile, cifar10_profile, cifar10_smoke_profile, get_profile, smoke_profile
from genlab.eval.efficiency import parameter_count
from genlab.matrix import (
    ALL_VARIANTS,
    COMBINATION_MODELS,
    MODELS,
    PILOT_VARIANTS,
    PRIMARY_VARIANTS,
    TRAIN_SEEDS,
    VARIANTS,
    base_model,
    build_cifar10_primary_matrix,
    build_cifar10_study_matrix,
    build_main_matrix,
    build_pilot_matrix,
    known_models,
)
from test_phase15_families import _write_cell
from test_phase16_grids import primary_dir  # noqa: F401  (fixture)
from test_phase18_samplers import PHASE18_INTEGRATOR_END

ROOT = Path(__file__).resolve().parent.parent
W_GRID = ("1.0", "1.5", "2.0", "3.0", "5.0", "8.0")
LATENT_IDS = (
    [f"{model}-ddim50-w{w}-s0" for model in ("ddpm_unet_latent_b8", "ddpm_dit_latent_b8") for w in ("1.0", "2.0")]
    + [f"ddpm_dit_latent_p2-ddim50-w{w}-s{seed}" for w in W_GRID for seed in TRAIN_SEEDS]
)
PHASE18_END = PHASE18_INTEGRATOR_END + len(LATENT_IDS)


def _primary_cells():
    return build_cifar10_primary_matrix(get_profile(False).evaluation)


# --------------------------------------------------------------------------------------
# 變體表、矩陣
# --------------------------------------------------------------------------------------


def test_the_three_variants_live_in_their_own_table() -> None:
    assert tuple(PRIMARY_VARIANTS) == ("ddpm_unet_latent_b8", "ddpm_dit_latent_b8", "ddpm_dit_latent_p2")
    assert not set(PRIMARY_VARIANTS) & (set(MODELS) | set(VARIANTS) | set(PILOT_VARIANTS) | set(COMBINATION_MODELS))
    assert set(PRIMARY_VARIANTS) <= set(known_models()) and set(PRIMARY_VARIANTS) <= set(ALL_VARIANTS)
    for name, base, field, override, origin in (
        ("ddpm_unet_latent_b8", "ddpm_unet_latent", "train", {"epochs": 384}, "ddpm_unet_latent"),
        ("ddpm_dit_latent_b8", "ddpm_dit_latent", "train", {"epochs": 384}, "ddpm_dit_latent"),
        ("ddpm_dit_latent_p2", "ddpm_dit_latent", "dit", {"patch_size": 2}, None),
    ):
        variant = PRIMARY_VARIANTS[name]
        assert (variant.base, variant.profile_field, dict(variant.overrides), variant.resume_from) == (base, field, override, origin)
        assert variant.trained and base_model(name) == base
    # 會「列舉」配方的地方看不到它們：訓練成本的 30 個配方、Flow Matching 的模型、協定格位
    assert not set(PRIMARY_VARIANTS) & set(registry.trained_recipes())
    assert not set(PRIMARY_VARIANTS) & set(registry.protocol_cells()) and not set(PRIMARY_VARIANTS) & set(registry.flow_models())


def test_phase18_appends_the_latent_control_cells(primary_dir) -> None:  # noqa: F811
    cells = _primary_cells()
    assert [c.cell_id for c in cells[PHASE18_INTEGRATOR_END:]] == LATENT_IDS
    assert PHASE18_END == len(cells) == 301 and len({c.cell_id for c in cells}) == 301
    by_id = {c.cell_id: c for c in cells}
    # 變體沿用基底的軸向；探針只有種子 0
    assert by_id["ddpm_unet_latent_b8-ddim50-w2.0-s0"].axis == "C"
    assert by_id["ddpm_dit_latent_b8-ddim50-w2.0-s0"].axis == by_id["ddpm_dit_latent_p2-ddim50-w3.0-s1"].axis == "CD"
    seeds = {}
    for cell in cells[PHASE18_INTEGRATOR_END:]:
        seeds.setdefault(cell.model, set()).add(cell.train_seed)
    assert seeds == {"ddpm_unet_latent_b8": {0}, "ddpm_dit_latent_b8": {0}, "ddpm_dit_latent_p2": {0, 1, 2}}
    # patch 2 的格位與 Phase 17 的 patch 1 一一對應，才能逐點比
    p1 = {(c.sampler, c.steps, c.w, c.train_seed) for c in cells if c.model == "ddpm_dit_latent"}
    p2 = {(c.sampler, c.steps, c.w, c.train_seed) for c in cells if c.model == "ddpm_dit_latent_p2"}
    assert p1 == p2 and len(p2) == 18
    assert all(by_id[i].nfe == (50 if "-w1.0-" in i else 100) for i in LATENT_IDS)


def test_no_other_matrix_gains_a_primary_variant() -> None:
    for cells, count in (
        (build_main_matrix(), 153),
        (build_pilot_matrix(cifar10_profile().evaluation), 22),
        (build_cifar10_study_matrix(cifar10_profile(2, 12).evaluation), 150),
    ):
        assert len(cells) == count and not any(c.model in PRIMARY_VARIANTS for c in cells)


# --------------------------------------------------------------------------------------
# 登錄表：spec、設定、網路
# --------------------------------------------------------------------------------------


def test_the_variants_build_the_networks_they_name() -> None:
    profile = cifar10_primary_profile()
    latent_unet = parameter_count(registry.build_network("ddpm_unet_latent", profile))
    expected = {
        # 名字: (骨幹, epoch 數, patch, token 數, 參數量)
        "ddpm_unet_latent_b8": ("unet", 384, None, None, latent_unet),
        "ddpm_dit_latent_b8": ("dit", 384, 1, 64, 12_107_276),
        "ddpm_dit_latent_p2": ("dit", 192, 2, 16, 12_125_744),
    }
    for name, (backbone, epochs, patch, tokens, params) in expected.items():
        spec = registry.spec(name)
        assert (spec.name, spec.backbone, spec.space, spec.objective, spec.checkpoint_stem) == (name, backbone, "latent", "eps", name)
        assert spec.protocol == ("ddim", 50) or backbone == "unet"
        config = registry.config_for(name, profile)
        assert config.train.epochs == epochs
        assert registry.checkpoint_path(name, 2, False).name == f"{name}_s2.pt"
        assert registry.train_summary_path(name, 0).as_posix() == f"results/train/{name}_s0.json"
        # 不管呼叫端有沒有先過 `config_for`，建出來的都是同一個網路
        for given in (profile, config):
            network = registry.build_network(name, given)
            assert parameter_count(network) == params, name
            if backbone == "dit":
                assert (network.config.patch_size, network.num_patches) == (patch, tokens)
                assert (network.config.image_size, network.config.in_channels) == (8, 12)
        if backbone == "dit":
            assert (config.dit.patch_size, config.dit.image_size, config.dit.in_channels) == (patch, 8, 12)
            assert registry.dit_config_for(name, config) == registry.dit_config_for(name, profile) == config.dit
    # ±10 % 的規則對潛空間 U-Net 檢查（§4.4）
    assert abs(12_125_744 - latent_unet) / latent_unet < 0.10
    # patch 2 的權重形狀與 patch 1 不同：載錯網路會直接報錯，不像 patch 1 與像素 DiT 那樣分不出來
    p1 = registry.build_network("ddpm_dit_latent", profile).state_dict()
    p2 = registry.build_network("ddpm_dit_latent_p2", profile).state_dict()
    assert p1["patch_embed.weight"].shape != p2["patch_embed.weight"].shape
    with pytest.raises(RuntimeError):
        registry.build_network("ddpm_dit_latent", profile).load_state_dict(p2)


def test_earlier_names_resolve_as_before() -> None:
    """`config_for` 與 `build_network` 要認得 Phase 18 的變體；早先各期的名字得到的設定一個欄位都不能變。"""
    profile = cifar10_primary_profile()
    assert registry.config_for("ddpm_unet_pixel", profile) is profile
    assert registry.config_for("ddpm_dit_pixel", profile) is profile and registry.dit_config_for("ddpm_dit_pixel", profile) == profile.dit
    latent = registry.config_for("ddpm_dit_latent", profile)
    assert (latent.dit.patch_size, latent.dit.image_size, latent.dit.in_channels) == (1, 8, 12) and latent.train == profile.train
    assert registry.config_for("fm_unet_latent", profile) is profile
    pilot = registry.config_for("ddpm_dit_pixel_b2", profile)
    assert pilot.train.epochs == 96 and pilot.dit == profile.dit
    assert registry.config_for("cvae_bern_pixel_sigma", profile).vae.likelihood == "gaussian"
    assert registry.build_network("ddpm_dit_pixel_b2", profile).config.patch_size == 2
    with pytest.raises(ValueError):
        registry.config_for("no_such_model", profile)


def test_patch_two_needs_a_latent_it_divides() -> None:
    """冒煙測試只能在 CIFAR-10 的冒煙設定上跑 patch 2：MNIST 冒煙的潛碼是 7×7。"""
    assert registry.build_network("ddpm_dit_latent_p2", cifar10_smoke_profile()).num_patches == 16
    with pytest.raises(ValueError, match="整除"):
        registry.build_network("ddpm_dit_latent_p2", smoke_profile())


# --------------------------------------------------------------------------------------
# train.py：只在主資料集目錄；探針沒有「從頭訓練」這條路
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", list(PRIMARY_VARIANTS))
def test_train_refuses_the_variants_outside_the_primary_directory(tmp_path, monkeypatch, model: str) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py", "--model", model, "--train-seed", "0"])
    with pytest.raises(SystemExit, match="cifar10_primary"):
        load_script("train").main()
    assert not (tmp_path / "checkpoints").exists() and not (tmp_path / "results").exists()


def _save_checkpoint(path: Path, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "step": epoch * 390, "total_seconds": 12.5}, path)


def test_a_probe_continues_its_origin_and_never_starts_from_scratch(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    train = load_script("train")
    probe, origin = "ddpm_dit_latent_b8", "ddpm_dit_latent"

    # 不是接續的變體：原樣回傳 --resume
    assert train.plan_continuation("ddpm_dit_latent_p2", "ddpm_dit_latent_p2", 0, False, False) == (False, None)
    assert train.plan_continuation("ddpm_unet_pixel", "ddpm_unet_pixel", 0, True, False) == (True, None)

    # origin 還沒有跑完：停下來，不建任何檔案
    with pytest.raises(FileNotFoundError, match=origin):
        train.plan_continuation(probe, probe, 0, False, False)
    _save_checkpoint(tmp_path / "checkpoints" / f"{origin}_s0_last.pt", 100)  # 只有續跑點、沒有最終檔：仍是沒跑完
    with pytest.raises(FileNotFoundError):
        train.plan_continuation(probe, probe, 0, False, False)
    assert not (tmp_path / "checkpoints" / f"{probe}_s0_last.pt").exists()

    # origin 跑完了：複製它的續跑點，回傳出處，而且一定續訓
    _save_checkpoint(tmp_path / "checkpoints" / f"{origin}_s0_last.pt", 192)
    _save_checkpoint(tmp_path / "checkpoints" / f"{origin}_s0.pt", 192)
    resume, provenance = train.plan_continuation(probe, probe, 0, False, False)
    assert resume is True and (provenance["model"], provenance["epoch"], provenance["step"]) == (origin, 192, 192 * 390)
    own = tmp_path / "checkpoints" / f"{probe}_s0_last.pt"
    assert own.exists() and torch.load(own, weights_only=False)["epoch"] == 192

    # 自己已經有續跑點：沒有加 --resume 就拒絕（否則 train() 會無視它、從頭開始）；加了就是一般的續跑
    with pytest.raises(SystemExit, match="--resume"):
        train.plan_continuation(probe, probe, 0, False, False)
    assert train.plan_continuation(probe, probe, 0, True, False) == (True, None)
    # 先導的探針走同一條路
    with pytest.raises(FileNotFoundError):
        train.plan_continuation("ddpm_unet_pixel_b2", "ddpm_unet_pixel_b2", 0, False, False)


# --------------------------------------------------------------------------------------
# reproduce.sh
# --------------------------------------------------------------------------------------


def test_reproduce_trains_the_probes_with_seed_zero_only() -> None:
    """`PRIMARY_SEED0_ONLY` 就是矩陣裡只有種子 0 格位的那些配方；少了它，每個探針會多訓練兩個沒有格位的網路。"""
    text = (ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")
    listed = re.search(r"^PRIMARY_SEED0_ONLY=\((.*?)\)$", text, re.MULTILINE).group(1).split()
    seeds: dict[str, set[int]] = {}
    for cell in build_cifar10_primary_matrix(cifar10_primary_profile().evaluation):
        seeds.setdefault(cell.model, set()).add(cell.train_seed)
    assert listed == [model for model, found in seeds.items() if found == {0} and registry.train_summary_path(model, 0) is not None]
    assert listed == [name for name, variant in PRIMARY_VARIANTS.items() if variant.resume_from]
    assert "seed0_only" in text and 'if [ "$seed" != 0 ] && seed0_only' in text


# --------------------------------------------------------------------------------------
# 預算檢查、表與 F16
# --------------------------------------------------------------------------------------

# 合成的 TSTR（依模型與 w）；其餘格位是 0.60。種子項 +0.4 pp。
def _write_control_cells(directory, *, p2: dict[float, float], probe_gain: dict[str, float] | None = None) -> None:
    base = {"ddpm_unet_latent": {1.0: 0.662, 2.0: 0.666}, "ddpm_dit_latent": {1.0: 0.682, 2.0: 0.664}}
    gains = probe_gain or {"ddpm_unet_latent_b8": 0.0, "ddpm_dit_latent_b8": 0.0}
    for cell in _primary_cells():
        tstr = 0.60 + 0.004 * cell.train_seed
        if cell.sampler == "ddim" and cell.steps == 50:
            if cell.model in base and cell.w in base[cell.model]:
                tstr = base[cell.model][cell.w] + 0.004 * cell.train_seed
            elif cell.model == "ddpm_dit_latent_p2" and cell.w in p2:
                tstr = p2[cell.w] + 0.004 * cell.train_seed
            elif cell.model in gains and cell.w in (1.0, 2.0):
                tstr = base[ALL_VARIANTS[cell.model].base][cell.w] + gains[cell.model]
        _write_cell(directory, cell, tstr=tstr)


def test_the_budget_check_asks_the_registry_cell_by_cell(primary_dir) -> None:  # noqa: F811
    aggregate = load_script("aggregate")
    profile = get_profile(False)
    assert aggregate.expected_epochs("ddpm_dit_latent_b8", profile) == 384
    assert aggregate.expected_epochs("ddpm_dit_latent_p2", profile) == aggregate.expected_epochs("ddpm_unet_pixel", profile) == 192
    assert aggregate.expected_epochs("no_such_model", profile) == 192

    _write_control_cells(primary_dir, p2={1.0: 0.680, 2.0: 0.664})
    cells = aggregate.load_cells()
    assert len(cells) == 301 and aggregate.study_budget_mismatch(cells, profile) == []
    # 有探針格位時主表照樣產生，而且仍是十列
    md_path, csv_path = aggregate.write_study_main_table(cells, profile)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 10
    assert "_b8" not in md_path.read_text(encoding="utf-8") and "_p2" not in md_path.read_text(encoding="utf-8")

    # 記成 192 的探針、記成 384 的一般格位：兩種都要被擋下
    wrong = [dict(c, metadata={"config": {"train": {"epochs": 192 if "_b8" in c["model"] else 384}, "data": {"name": "cifar10"}}})
             for c in cells if c["cell_id"] in ("ddpm_dit_latent_b8-ddim50-w2.0-s0", "ddpm_dit_latent-ddim50-w2.0-s0")]
    problems = aggregate.study_budget_mismatch(wrong, profile)
    assert len(problems) == 2 and "該有的是 cifar10 / 384" in "".join(problems) and "該有的是 cifar10 / 192" in "".join(problems)
    with pytest.raises(SystemExit, match="主表拒絕產生"):
        aggregate.write_study_main_table(wrong, profile)


def test_the_probe_verdict_and_the_patch_outcome_follow_the_rule() -> None:
    aggregate = load_script("aggregate")
    verdict = aggregate.probe_verdict
    assert verdict(0.5, 1.0, 1.0) == "inside" and verdict(-1.0, 1.0, 1.0) == "inside"
    assert verdict(1.5, 1.0, 1.0) == "better" and verdict(-1.5, 1.0, 1.0) == "worse"
    # ln FD 越低越好：下降是進步
    assert verdict(-0.3, 0.2, -1.0) == "better" and verdict(0.3, 0.2, -1.0) == "worse"
    assert verdict(None, 1.0, 1.0) == "undetermined" and verdict(0.5, None, 1.0) == "undetermined"

    outcome = aggregate.patch_outcome
    # (patch 1 − U-Net, 它的 MRD, patch 2 − U-Net, MRD, patch 1 − patch 2, MRD)
    assert outcome(0.5, 1.0, 9.0, 1.0, 9.0, 1.0) == "no_advantage"      # 沒有優勢：後面的數字不看
    assert outcome(1.0, 1.0, 2.0, 1.0, 0.0, 1.0) == "no_advantage"      # 剛好等於 MRD 不算超過
    assert outcome(2.0, 1.0, 1.8, 1.0, 0.2, 1.0) == "holds"
    assert outcome(2.0, 1.0, 0.3, 1.0, 1.7, 1.0) == "gone"
    assert outcome(3.0, 1.0, 1.5, 1.0, 1.5, 1.0) == "partly"
    assert outcome(2.0, 1.0, 2.9, 1.0, -1.6, 1.0) == "other"            # patch 2 反而高於 patch 1 超過 MRD
    assert outcome(2.0, 1.0, -1.5, 1.0, 3.5, 1.0) == "other"            # patch 2 低於 U-Net 超過 MRD
    assert outcome(None, 1.0, 1.0, 1.0, 1.0, 1.0) == "undetermined" and outcome(2.0, 1.0, None, 1.0, 1.0, 1.0) == "undetermined"
    assert aggregate.is_budget_probe("ddpm_dit_latent_b8") and aggregate.is_budget_probe("ddpm_unet_pixel_b2")
    assert not aggregate.is_budget_probe("ddpm_dit_latent_p2") and not aggregate.is_budget_probe("ddpm_dit_latent")


@pytest.mark.parametrize(("p2_w1", "expected"), [(0.680, "計算量相近時仍然成立"), (0.664, "優勢隨 patch 2 消失"), (0.672, "部分")])
def test_the_latent_control_table_states_the_outcomes(primary_dir, p2_w1: float, expected: str) -> None:  # noqa: F811
    """合成的資料：w = 1 上 patch 1 比潛空間 U-Net 高 2 pp（有優勢），w = 2 上低 0.2 pp（沒有優勢）。

    每一組的種子標準差是 0.4 pp，兩組合併的 MRD 是 2.776 × 0.4 × √(2/3) ≈ 0.907 pp。
    """
    aggregate = load_script("aggregate")
    _write_control_cells(primary_dir, p2={1.0: p2_w1, 2.0: 0.664},
                         probe_gain={"ddpm_unet_latent_b8": 0.003, "ddpm_dit_latent_b8": 0.020})
    cells = aggregate.load_cells()
    mrd = aggregate.minimum_resolvable_difference(0.4, 3, 4)
    assert mrd == pytest.approx(2.776 * 0.4 * math.sqrt(2 / 3))

    patch = aggregate.patch_summary(cells, 1.0)["metrics"]["TSTR (pp)"]
    assert patch["advantage"] == pytest.approx(2.0) and patch["mrd_advantage"] == pytest.approx(mrd)
    assert patch["p2_minus_unet"] == pytest.approx(100 * (p2_w1 - 0.662)) and patch["p1_minus_p2"] == pytest.approx(100 * (0.682 - p2_w1))
    assert aggregate.PATCH_OUTCOME_TEXT[patch["outcome"]].startswith(expected)
    # 交互作用：(潛空間 DiT − 潛空間 U-Net) − (像素 DiT − 像素 U-Net)；像素的兩組在合成資料裡相同，所以就是前一個差
    assert patch["interactions"]["p1"][0] == pytest.approx(2.0)
    assert patch["interactions"]["p1"][1] == pytest.approx(aggregate.contrast_threshold(0.4, 3, 8, (1.0, -1.0, -1.0, 1.0)))
    assert patch["interactions"]["p2"][0] == pytest.approx(100 * (p2_w1 - 0.662))
    assert aggregate.patch_summary(cells, 2.0)["metrics"]["TSTR (pp)"]["outcome"] == "no_advantage"

    # 預算探針：單一種子，門檻借用兩個原配方的合併標準差（0.4 pp，自由度 4）
    probe = aggregate.budget_probe_summary(cells, 1.0)["metrics"]["TSTR (pp)"]
    single, double = 2.776 * 0.4 * math.sqrt(2), 2.776 * 0.4 * 2
    rows = {row["probe"]: row for row in probe["rows"]}
    assert rows["ddpm_unet_latent_b8"]["change"] == pytest.approx(0.3) and rows["ddpm_unet_latent_b8"]["verdict"] == "inside"
    assert rows["ddpm_dit_latent_b8"]["change"] == pytest.approx(2.0) and rows["ddpm_dit_latent_b8"]["verdict"] == "better"
    assert rows["ddpm_dit_latent_b8"]["threshold"] == pytest.approx(single) and rows["ddpm_dit_latent_b8"]["seed"] == 0
    assert probe["gap_change"] == pytest.approx(1.7) and probe["gap_threshold"] == pytest.approx(double) and probe["gap_verdict"] == "inside"
    assert probe["dof"] == 4 and probe["pooled_std"] == pytest.approx(0.4)

    md_path, csv_path = aggregate.write_latent_dit_control_tables(cells)
    text = md_path.read_text(encoding="utf-8")
    assert f"- w = 1：**{expected}" in text and "- w = 2：**patch 1 對潛空間 U-Net 沒有超過 MRD 的優勢" in text
    assert "- 潛空間 DiT（patch 1）：TSTR 變化 +2.00 pp" in text and "**仍在進步**" in text
    assert "- 潛空間 U-Net：TSTR 變化 +0.30 pp" in text and "**沒有分辨出變化**" in text
    assert "- DiT 減 U-Net 的差：變化 +1.70 pp" in text
    for caveat in ("只有一個種子", "這是假設", "不等於已經收斂", "分不開它們", "## 預算探針", "## patch 2", "### 整條 w 曲線"):
        assert caveat in text
    assert "MNIST" not in text
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows_csv = list(csv.DictReader(handle))
    assert {r["section"] for r in rows_csv} == {"budget_probe", "efficiency", "patch"}
    outcome_rows = [r for r in rows_csv if (r["section"], r["w"], r["metric"], r["label"]) == ("patch", "1.0", "TSTR (pp)", "outcome")]
    assert len(outcome_rows) == 1 and outcome_rows[0]["verdict"] == patch["outcome"]

    record = aggregate.make_f16(cells)
    assert record["figure_id"] == "F16" and (primary_dir / "figures" / record["file"]).exists()
    assert "F16" in aggregate.F_SERIES_IDS and aggregate.make_f16 in aggregate.F_SERIES and "MNIST" not in record["caption"]

    # F3 不畫預算探針（單一種子），但畫 patch 2 與新的取樣器
    points = aggregate.f3_points(cells)
    assert not any(aggregate.is_budget_probe(model) for model, _, _ in points)
    assert ("ddpm_dit_latent_p2", "ddim", 50) in points and ("ddpm_unet_pixel", "ddimmid", 5) in points
    # 組合表的那一句跟著探針格位改；七個角的數字不受變體影響
    combos = aggregate.write_combination_tables(cells)[0].read_text(encoding="utf-8")
    assert "預算探針（種子 0，兩倍的預算）在 `latent_dit_controls` 表" in combos and "沒有預算探針" not in combos
    assert set(c["model"] for c in aggregate.combination_corners().values()) == {
        "ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel", *COMBINATION_MODELS}


def test_the_combination_table_keeps_its_sentence_without_probe_cells(primary_dir) -> None:  # noqa: F811
    aggregate = load_script("aggregate")
    for cell in _primary_cells()[:246]:
        _write_cell(primary_dir, cell, tstr=0.60 + 0.004 * cell.train_seed)
    cells = aggregate.load_cells()
    combos = aggregate.write_combination_tables(cells)[0].read_text(encoding="utf-8")
    assert "(4) 潛空間 DiT 沒有預算探針，它在這個預算下是否收斂沒有量過。" in combos and "latent_dit_controls" not in combos
    assert aggregate.write_latent_dit_control_tables(cells) == () and aggregate.make_f16(cells) is None


def test_the_latent_control_outputs_exist_only_in_the_primary_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    aggregate = load_script("aggregate")
    fake = [{"model": "ddpm_dit_latent_p2", "sampler": "ddim", "steps": 50, "w": 1.0, "train_seed": 0, "valid": True,
             "efficiency": {"nfe": 50}, "tstr": {"accuracy": 0.6}, "features": {"fd": 5.0, "prdc": {"coverage": 0.9}}}]
    assert aggregate.write_latent_dit_control_tables(fake) == () and aggregate.make_f16(fake) is None
    assert not (tmp_path / "results").exists() and not (tmp_path / "figures").exists()
