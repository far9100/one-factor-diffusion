# scripts/reproduce.sh 的骨架（plan.md §3.4、§5 Phase 7 任務 2）。
"""重現腳本本身不含計算，要測的是它的骨架：MNIST 十一個階段的順序、每個階段都有估時、
`--from` 從指定的階段接續、未知的階段被拒絕；`--dataset` 的三個 CIFAR-10 目錄各是七個階段與各自的訓練清單。用 subprocess 跑真正的 bash，因為要測的
是 shell 的行為；找不到 bash 的機器跳過。Windows 上 PATH 裡可能先出現 WSL 的
System32\bash.exe（另一個作業系統，沒有 uv），所以優先用 Git 自帶的 bash。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STAGES = ["env", "reference", "ae", "train", "baselines", "matrix", "ablation", "robustness", "train_cost", "figures", "aggregate"]


def _find_bash() -> str | None:
    git = shutil.which("git")
    if git:
        try:
            exec_path = subprocess.run([git, "--exec-path"], capture_output=True, text=True, check=True).stdout.strip()
            for candidate in ("usr/bin/bash.exe", "bin/bash.exe", "usr/bin/bash", "bin/bash"):
                path = Path(exec_path).resolve().parents[2] / candidate
                if path.exists():
                    return str(path)
        except (subprocess.CalledProcessError, IndexError, OSError):
            pass
    found = shutil.which("bash")
    if found and "system32" not in found.lower() and "windowsapps" not in found.lower():
        return found
    return None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="沒有可用的 bash")


def _dry_run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, "scripts/reproduce.sh", "--dry-run", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
    )


def test_dry_run_lists_every_stage_in_order_with_an_eta() -> None:
    result = _dry_run()
    assert result.returncode == 0, result.stderr
    positions = [result.stdout.find(f"：{stage} ===") for stage in STAGES]
    assert all(p >= 0 for p in positions), result.stdout
    assert positions == sorted(positions)
    assert result.stdout.count("估時：") == len(STAGES)
    # dry-run 只列出，不執行：矩陣與彙整的指令要出現，「完成」不能出現。
    assert "run_matrix.py --run" in result.stdout and "scripts/aggregate.py" in result.stdout
    assert "=== 完成 ===" not in result.stdout
    # Phase 8 的兩個階段：baselines 訓練三個家族並算 E 的似然，ablation 走登錄表的變體清單再跑消融矩陣。
    assert "train_gan.py --model cgan_sn_pixel" in result.stdout or "跳過 cgan_sn_pixel" in result.stdout
    assert "reference.py --binarise" in result.stdout
    assert "reference.py --probe-null" in result.stdout
    assert "reference.py --blur" in result.stdout
    assert "run_matrix.py --ablation --run" in result.stdout
    assert "cvae_bern_pixel_dz2" in result.stdout and "cgan_mlp2014_pixel_minimax" in result.stdout
    # Phase 9：γ = 0.01 的新變體在清單裡，E-lik 的每個種子都算 k = 100 的似然
    assert "cvae_bern_pixel_cbwarp001" in result.stdout
    assert ("--model cvae_bern_pixel_sigma --train-seed 2 --likelihood --iwae-k 100" in result.stdout
            or "跳過 cvae_bern_pixel_sigma s2 的似然" in result.stdout)
    # Phase 9 的 robustness 階段：參考列、兩個矩陣的重打分與協定 judge 的比對
    assert "reference.py --robust-spaces" in result.stdout
    assert "rescore.py --run --all-spaces --ablation" in result.stdout and "rescore.py --check --ablation" in result.stdout
    assert ("train_ae.py --train-seed 1" in result.stdout) or ("跳過 ae_s1" in result.stdout)
    # Phase 10 的 train_cost 階段：訓練 FLOPs 與前後有錨點的短跑
    assert "train_cost.py --run" in result.stdout


def test_from_starts_at_the_named_stage_and_runs_to_the_end() -> None:
    result = _dry_run("--from", "figures")
    assert result.returncode == 0, result.stderr
    assert "：figures ===" in result.stdout and "：aggregate ===" in result.stdout
    assert "：train ===" not in result.stdout and "：matrix ===" not in result.stdout


def test_unknown_stage_is_rejected() -> None:
    result = _dry_run("--from", "nowhere")
    assert result.returncode != 0
    assert "nowhere" in result.stderr


PILOT_STAGES = ["env", "reference", "ae", "train", "matrix", "figures", "aggregate"]


def test_cifar10_dry_run_lists_the_pilot_stages_in_the_run_directory() -> None:
    """Phase 11（plan.md §3.4、Phase 11 任務 5）：七個階段依序、各有估時，指令在 runs/cifar10/ 裡往上兩層找腳本。"""
    result = _dry_run("--dataset", "cifar10")
    assert result.returncode == 0, result.stderr
    positions = [result.stdout.find(f"：{stage} ===") for stage in PILOT_STAGES]
    assert all(p >= 0 for p in positions), result.stdout
    assert positions == sorted(positions)
    assert result.stdout.count("估時：") == len(PILOT_STAGES)
    assert f"/{len(PILOT_STAGES)}：" in result.stdout
    for stage in ("baselines", "ablation", "robustness", "train_cost"):
        assert f"：{stage} ===" not in result.stdout
    assert "runs/cifar10" in result.stdout
    assert "../../scripts/run_matrix.py --run" in result.stdout and "../../scripts/aggregate.py" in result.stdout
    assert "--binarise" not in result.stdout
    # 訓練：種子 0 的六個網路，接著預算探針（任務 7 的順序）；只在 train 階段裡找，reference 階段也會提到兩個骨幹
    train = result.stdout[result.stdout.find("：train ==="):result.stdout.find("：matrix ===")]
    order = ["ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel", "cvae_bern_pixel_sigma",
             "cgan_sn_pixel", "ddpm_unet_pixel_b2", "ddpm_unet_pixel_b4", "ddpm_dit_pixel_b2"]
    found = [max(train.find(f"--model {name} --train-seed 0"), train.find(f"跳過 {name} s0")) for name in order]
    assert all(p >= 0 for p in found) and found == sorted(found), train
    assert "=== 完成 ===" not in result.stdout


def test_cifar10_trains_every_budget_probe_of_the_pilot_matrix_after_its_origin() -> None:
    """先導矩陣用到的每個預算探針都要在 train 階段訓練，而且排在它接續的網路之後。

    探針清單取自 `matrix.PILOT_VARIANTS`，不在這裡另抄一份：Phase 12 在矩陣裡加了 `ddpm_dit_pixel_b4`，
    重現腳本的 `PILOT_RUNS` 卻沒跟著加，從頭重現時那 2 格會因為沒有 checkpoint 而失敗（CHANGELOG `2026-12-21-06`）。
    """
    from genlab.matrix import PILOT_VARIANTS

    result = _dry_run("--dataset", "cifar10")
    assert result.returncode == 0, result.stderr
    train = result.stdout[result.stdout.find("：train ==="):result.stdout.find("：matrix ===")]

    def at(name: str) -> int:
        return max(train.find(f"--model {name} --train-seed 0"), train.find(f"跳過 {name} s0"))

    for probe, variant in PILOT_VARIANTS.items():
        assert at(probe) >= 0, f"{probe} 不在先導的 train 階段裡"
        assert 0 <= at(variant.resume_from) < at(probe), f"{probe} 必須排在 {variant.resume_from} 之後"


def test_cifar10_b2_dry_run_lists_the_study_runs_in_the_study_directory() -> None:
    """Phase 12（plan.md §3.2、§4.9）：研究目錄是同樣七個階段，但訓練是六個配方 × 三個種子、沒有預算探針，矩陣是 150 格。

    先導與研究共用資料集與腳本，只差在標記檔，所以最容易寫錯的就是把 `--dataset` 的值直接當成
    `GENLAB_DATASET`（研究目錄會變成資料集 `cifar10_b2`，所有腳本立刻失敗）或沿用先導的九個訓練。
    """
    result = _dry_run("--dataset", "cifar10_b2")
    assert result.returncode == 0, result.stderr
    positions = [result.stdout.find(f"：{stage} ===") for stage in PILOT_STAGES]
    assert all(p >= 0 for p in positions), result.stdout
    assert positions == sorted(positions)
    assert result.stdout.count("估時：") == len(PILOT_STAGES)
    assert "runs/cifar10_b2" in result.stdout
    assert "../../scripts/run_matrix.py --run" in result.stdout
    assert "/150 格有紀錄" in result.stdout
    train = result.stdout[result.stdout.find("：train ==="):result.stdout.find("：matrix ===")]
    models = ["ddpm_unet_pixel", "fm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel",
              "cvae_bern_pixel_sigma", "cgan_sn_pixel"]
    for name in models:
        for seed in (0, 1, 2):
            assert (f"--model {name} --train-seed {seed}" in train) or (f"跳過 {name} s{seed}" in train), train
    # 預算探針是先導的東西：研究目錄用標記檔的 budget_multiplier，不再另外接續訓練
    for probe in ("ddpm_unet_pixel_b2", "ddpm_unet_pixel_b4", "ddpm_dit_pixel_b2"):
        assert f"--model {probe} " not in train and f"跳過 {probe} " not in train, train


def test_cifar10_primary_dry_run_lists_the_recipes_of_its_matrix() -> None:
    """Phase 13 起的主資料集目錄（plan.md §5 Phase 13 任務 2、Phase 14 任務 2、Phase 15 任務 2）：同樣七個階段，訓練是矩陣用到的配方。

    Phase 13 是基準、Phase 14 加 Flow Matching 與 DiT、Phase 15 加潛空間、VAE 與 GAN，各三個種子；
    預算由標記檔決定，所以沒有先導的預算探針。VAE 與 GAN 各走自己的訓練腳本。
    """
    result = _dry_run("--dataset", "cifar10_primary")
    assert result.returncode == 0, result.stderr
    positions = [result.stdout.find(f"：{stage} ===") for stage in PILOT_STAGES]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), result.stdout
    assert "runs/cifar10_primary" in result.stdout
    train = result.stdout[result.stdout.find("：train ==="):result.stdout.find("：matrix ===")]
    models = ("ddpm_unet_pixel", "fm_unet_pixel", "ddpm_dit_pixel", "ddpm_unet_latent", "cvae_bern_pixel_sigma", "cgan_sn_pixel",
              "fm_unet_latent", "ddpm_dit_latent", "fm_dit_latent")  # 最後三個是 Phase 17 的組合配方，都走 train.py
    for model in models:
        for seed in (0, 1, 2):
            assert (f"--model {model} --train-seed {seed}" in train) or (f"跳過 {model} s{seed}" in train), train
    for script, model in (("train_vae.py", "cvae_bern_pixel_sigma"), ("train_gan.py", "cgan_sn_pixel")):
        assert (f"{script} --model {model} " in train) or (f"跳過 {model} s0" in train), train
    for probe in ("ddpm_unet_pixel_b2", "ddpm_unet_pixel_b4", "ddpm_dit_pixel_b2"):
        assert f"--model {probe} " not in train and f"跳過 {probe} " not in train, train
    # Phase 18：patch 2 的潛空間 DiT 三個種子；兩個預算探針只有種子 0（矩陣裡它們只有種子 0 的格位），排在 origin 之後
    for seed in (0, 1, 2):
        assert (f"--model ddpm_dit_latent_p2 --train-seed {seed}" in train) or (f"跳過 ddpm_dit_latent_p2 s{seed}" in train), train
    for probe in ("ddpm_unet_latent_b8", "ddpm_dit_latent_b8"):
        assert (f"--model {probe} --train-seed 0" in train) or (f"跳過 {probe} s0" in train), train
        for seed in (1, 2):
            assert f"--model {probe} --train-seed {seed}" not in train and f"跳過 {probe} s{seed}" not in train, train
        origin = probe[: -len("_b8")]
        origin_at = max(train.find(f"跳過 {origin} s2"), train.find(f"--model {origin} --train-seed 2"))
        assert 0 <= origin_at < max(train.find(f"--model {probe} "), train.find(f"跳過 {probe} "))
    # Phase 13 到 15 的 18 個、Phase 17 的 9 個，加 Phase 18 的 3 + 2 個
    assert f"/{3 * len(models) + 5} 個主資料集網路有紀錄" in train
    # Phase 17：主資料集目錄是八個階段，matrix 之後多一個 diagnostics（另外兩個 CIFAR-10 目錄仍是七個）
    assert f"/{len(PILOT_STAGES) + 1}：" in result.stdout and result.stdout.count("估時：") == len(PILOT_STAGES) + 1
    assert result.stdout.find("：matrix ===") < result.stdout.find("：diagnostics ===") < result.stdout.find("：figures ===")
    assert "dit_guidance.py --run" in result.stdout and "/24 組交換有紀錄" in result.stdout
    # Phase 18：診斷之前先檢核包裝；矩陣之前先做三個新取樣器的實作檢核，紀錄已經在就不重做
    assert result.stdout.find("dit_guidance.py --check") < result.stdout.find("dit_guidance.py --run")
    assert "組移植與時間窗有紀錄" in result.stdout
    matrix = result.stdout[result.stdout.find("：matrix ==="):result.stdout.find("：diagnostics ===")]
    checked = (ROOT / "runs/cifar10_primary/results/phase18/sampler_check.json").exists()
    assert ("sampler_check.py" in matrix) == (not checked)
    if not checked:
        assert matrix.find("sampler_check.py") < matrix.find("run_matrix.py --run")
    for other in ("cifar10", "cifar10_b2"):
        out = _dry_run("--dataset", other).stdout
        assert "diagnostics" not in out and "sampler_check.py" not in out
    for model in models[-3:]:
        assert f"train_vae.py --model {model} " not in train and f"train_gan.py --model {model} " not in train
    # Phase 13 的 12 格、Phase 14 的 24 格、Phase 15 的 18 格、Phase 16 的 102 格，加上 Phase 17、18 往後接的
    from genlab.config import cifar10_primary_profile
    from genlab.matrix import build_cifar10_primary_matrix

    total = len(build_cifar10_primary_matrix(cifar10_primary_profile().evaluation))
    assert total >= 156 and f"/{total} 格有紀錄" in result.stdout


def test_cifar10_rejects_mnist_only_stages_and_unknown_datasets() -> None:
    result = _dry_run("--dataset", "cifar10", "--from", "baselines")
    assert result.returncode != 0 and "baselines" in result.stderr
    result = _dry_run("--dataset", "imagenet")
    assert result.returncode != 0 and "imagenet" in result.stderr
