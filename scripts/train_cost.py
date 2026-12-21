# 訓練成本（plan.md §4.7 第 5 項、§3.4，Phase 10）：每個有訓練的配方的訓練 FLOPs 與受控短跑量測。
"""記錄下來的訓練秒數是 wall-clock：同一時段別的程式佔用 GPU 或 CPU 都算在裡面，事後也扣不掉。

這支腳本給每個配方兩個不受那種佔用影響的數字，擺在記錄值旁邊，不取代它（作者 2026-09-14 的決定）：

- **訓練 FLOPs**：`FlopCounterMode` 包住真正的訓練函式（`training.train` 或 `training_gan.train_gan`）跑 2 步與 4 步，
  差的一半是一步的計算量，乘上配方預算的步數（MNIST 的協定預算是 18,720 步）。取差是為了抵銷只做一次的計算（建網路、GAN 的 standing statistics）。
  別的程式怎麼佔用機器，這個數字都不變。
- **受控短跑**：同一個函式在新的子行程裡跑 1 個暖身 epoch 加 3 個計時 epoch。最快的計時 epoch × 預算的 epoch 數
  （MNIST 是 40）是無干擾訓練秒數的估計：別的程式只會讓一個 epoch 變長，不會讓它變短。

一批短跑的前後各量一次兩個錨點：`cvae_bern_pixel` 的一步小到瓶頸在主機送核心，`ddpm_unet_pixel` 的瓶頸在 GPU。
任何一次偏離它三個記錄種子中位數 epoch 的最小值超過 10 %（快或慢都算），整批都不寫量測紀錄——那表示這一批自己也受了
干擾，或者驅動與軟體已經和記錄的訓練不同，估計值不能拿去對照記錄值。

模型名用配方本身，資料順序與雜訊的種子鍵與正式訓練相同，短跑走的是正式訓練前四個 epoch 的同一條軌跡；
checkpoint 寫到暫存目錄、每個配方結束就刪。這支腳本不寫 `checkpoints/`、`results/train/`、`results/phase8/`，
紀錄永不覆寫（§2.4 第 3 條）。`--run` 只量 `--missing` 列出的缺口；主行程不碰 CUDA，計數與每一次短跑都在自己的子行程裡，
一個配方的 CUDA 狀態（cuDNN 挑過的演算法、配置器的快取）不會帶進下一個配方的計時。

`reproduce.sh` 只在 MNIST（倉庫根目錄）跑這個階段；預算與資料量都從工作目錄的 profile 讀，不寫死。
"""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

import genlab.training as training_module
from genlab import registry
from genlab.config import Profile, get_profile, replace
from genlab.data import Split, load_split, steps_per_epoch
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.efficiency import count_training_gflops
from genlab.matrix import TRAIN_SEEDS
from genlab.training import LossFn, train
from genlab.training_gan import train_gan
from genlab.utils import (
    TRAIN_COST_BATCHES_DIR,
    TRAIN_COST_DIR,
    TRAIN_COST_FLOPS_DIR,
    TRAIN_COST_TIMING_DIR,
    metadata_block,
    read_json,
    setup_runtime,
    utc_timestamp,
    write_json,
)

SCRIPT = Path(__file__).resolve()

# §4.9 的 Phase 10 常數
WARMUP_EPOCHS = 1
TIMED_EPOCHS = 3
FLOPS_STEPS = (2, 4)
ANCHORS = ("cvae_bern_pixel", "ddpm_unet_pixel")
ANCHOR_TOLERANCE = 0.10
# 短跑用第一個訓練種子的種子鍵：一步的計算量與種子無關，選哪一個都一樣，固定下來紀錄才能重現。
BENCH_TRAIN_SEED = TRAIN_SEEDS[0]
# dry run 的估時：每個子行程的直譯器啟動、torch 匯入、載入訓練集與每個 epoch 之後寫 checkpoint 的時間，
# 以及一個配方的 FLOPs 計數（跑 6 步加建網路）。只用來估時，不進任何紀錄。
SUBPROCESS_SECONDS = 20.0
FLOPS_SECONDS_PER_RECIPE = 5.0
# 暫存目錄的根；None 是系統的暫存目錄（測試換成 tmp_path）。
STAGING_ROOT: Path | None = None
# 批次紀錄裡的 GPU 狀態：只記 GPU 本身，不記行程清單（紀錄是版控的，行程清單帶著使用者開著的程式與路徑）。
GPU_QUERY = ("name", "driver_version", "utilization.gpu", "memory.used", "memory.total", "power.draw", "pstate", "temperature.gpu")
ROLE_TEXT = {"before": "批次前的錨點", "recipe": "配方", "after": "批次後的錨點"}


# --------------------------------------------------------------------------------------
# 配方與紀錄的位置
# --------------------------------------------------------------------------------------


def select(names: tuple[str, ...], pattern: str | None) -> list[str]:
    return [name for name in names if pattern is None or fnmatch.fnmatch(name, pattern)]


def flops_path(recipe: str) -> Path:
    return TRAIN_COST_FLOPS_DIR / f"{recipe}.json"


def timing_path(recipe: str) -> Path:
    return TRAIN_COST_TIMING_DIR / f"{recipe}.json"


def batch_path(batch_id: str) -> Path:
    return TRAIN_COST_BATCHES_DIR / f"{batch_id}.json"


def recorded_reference(recipe: str) -> dict | None:
    """記錄的訓練裡這個配方的參考 epoch 秒數：每個種子取中位數 epoch，種子之間取最小。錨點拿它比對，dry run 拿它估時。

    種子之內取中位數去掉偶發的慢 epoch，種子之間取最小去掉整段受干擾的那幾次；兩者都讓參考值更接近安靜機器上的數字。
    """
    rows = []
    for seed in TRAIN_SEEDS:
        path = registry.train_summary_path(recipe, seed)
        if path is None or not path.exists():
            continue
        epochs = read_json(path).get("epoch_seconds") or []
        if epochs:
            rows.append((statistics.median(epochs), str(path)))
    if not rows:
        return None
    value, source = min(rows)
    return {"reference_epoch_seconds": value, "source": source, "sources": [path for _, path in rows]}


# --------------------------------------------------------------------------------------
# 量測
# --------------------------------------------------------------------------------------


class Recipe(NamedTuple):
    """一個配方實際要跑的東西：套用變體後的 profile、給訓練函式的設定與損失（GAN 沒有單一損失），以及預算。

    用 NamedTuple 而不是 dataclass：測試以 `load_script` 載入腳本，模組不在 `sys.modules` 裡，dataclass 解析延遲註解時會找不到它。
    """

    name: str
    family: str
    profile: Profile
    config: object
    loss_fn: LossFn | None
    budget_epochs: int
    budget_steps: int


def build_recipe(name: str, base_profile: Profile, device: torch.device, *, smoke: bool) -> Recipe:
    """設定、網路與損失都問登錄表，與 `train.py`、`train_vae.py`、`train_gan.py` 取的是同一份（§2.2 第 4 條）。"""
    s = registry.spec(name)
    profile = registry.config_for(name, base_profile)
    if s.family == "gan":
        cfg = registry.gan_config_for(name, profile)
        return Recipe(name, s.family, profile, cfg, None, cfg.epochs, cfg.budget_updates)
    if s.family == "vae":
        cfg = profile.vae_train
        loss_fn = registry.training_loss_fn(name, profile)
    else:
        cfg = profile.train
        schedule = NoiseSchedule(profile.schedule, device=device)
        wrapper = registry.load_autoencoder(profile, smoke, device) if s.space == "latent" else None
        loss_fn = registry.training_loss_fn(name, profile, schedule=schedule, wrapper=wrapper)
    images = cfg.train_images if cfg.train_images is not None else profile.data.train_size
    budget_steps = cfg.epochs * steps_per_epoch(images, cfg.batch_size, cfg.drop_last)
    return Recipe(name, s.family, profile, cfg, loss_fn, cfg.epochs, budget_steps)


@contextmanager
def bench_checkpoint_dir() -> Iterator[Path]:
    """短跑的 checkpoint 寫進暫存目錄，結束就刪（§3.3）。

    `training.checkpoint_paths` 在呼叫時才讀 `training.CHECKPOINT_DIR`，`training_gan` 也經它取路徑，所以換掉這一個名字
    就同時換掉兩個迴圈的落點（測試用 monkeypatch 做的是同一件事）；離開時換回原值，正式的 `checkpoints/` 從頭到尾沒被指到。
    """
    original = training_module.CHECKPOINT_DIR
    directory = Path(tempfile.mkdtemp(prefix="genlab_bench_", dir=STAGING_ROOT))
    training_module.CHECKPOINT_DIR = directory
    try:
        yield directory
    finally:
        training_module.CHECKPOINT_DIR = original
        shutil.rmtree(directory, ignore_errors=True)


def run_recipe(
    recipe: Recipe, split: Split, device: torch.device, *, epochs: int, updates_per_epoch: int | None = None
) -> dict:
    """配方的訓練函式跑 `epochs` 個 epoch，回傳它的摘要；沒有日誌、快照與探針，也不續跑。

    擴散與 VAE 的一個 epoch 是 `split` 走一遍；GAN 的一個 epoch 是 `updates_per_epoch` 次 G 更新（預設照預算：`budget_updates / epochs`，MNIST 是 468）。
    """
    if recipe.family == "gan":
        per_epoch = updates_per_epoch if updates_per_epoch is not None else recipe.config.budget_updates // recipe.config.epochs
        config = replace(recipe.config, epochs=epochs, budget_updates=epochs * per_epoch)
        return train_gan(config=config, model_name=recipe.name, train_seed=BENCH_TRAIN_SEED, split=split, device=device)
    return train(
        model_factory=lambda: registry.build_network(recipe.name, recipe.profile),
        model_name=recipe.name,
        train_seed=BENCH_TRAIN_SEED,
        split=split,
        loss_fn=recipe.loss_fn,
        config=replace(recipe.config, epochs=epochs),
        device=device,
    )


def count_recipe_flops(recipe: Recipe, split: Split, device: torch.device) -> dict:
    """訓練函式跑 2 步與 4 步各數一次 FLOPs；差的一半是一步，乘預算步數是訓練 FLOPs（§4.7 第 5 項）。

    擴散與 VAE 取訓練集最前面恰好 k 批的影像跑 1 個 epoch（`drop_last`，所以恰好 k 步）；GAN 直接把預算設成 k 次 G 更新。
    兩次都做了一樣的一次性計算（建網路、standing statistics），相減就消掉；第 1 步若有額外的計算，也同時在兩次裡。
    """
    batch = recipe.config.batch_size
    counts = []
    for steps in FLOPS_STEPS:
        with bench_checkpoint_dir():
            if recipe.family == "gan":
                counts.append(count_training_gflops(lambda: run_recipe(recipe, split, device, epochs=1, updates_per_epoch=steps)))
                continue
            if len(split) < steps * batch:
                raise ValueError(f"訓練集只有 {len(split)} 張，數 {steps} 步要 {steps * batch} 張")
            head = Split(images=split.images[: steps * batch], labels=split.labels[: steps * batch])
            counts.append(count_training_gflops(lambda: run_recipe(recipe, head, device, epochs=1)))
    low, high = FLOPS_STEPS
    per_step = (counts[1] - counts[0]) / (high - low)
    return {
        "recipe": recipe.name,
        "family": recipe.family,
        "counted_steps": list(FLOPS_STEPS),
        "flops_at_counted_steps": [round(gflops * 1e9) for gflops in counts],
        "gflops_per_step": per_step,
        "budget_steps": recipe.budget_steps,
        "train_flops": per_step * 1e9 * recipe.budget_steps,
        "batch_size": batch,
    }


def time_recipe(recipe: Recipe, split: Split, device: torch.device) -> dict:
    """1 個暖身 epoch 加 3 個計時 epoch；估計 = 最快的計時 epoch × 預算的 epoch 數（§4.7 第 5 項）。

    暖身 epoch 不計：它包含 CUDA 的初始化、cuDNN 挑演算法與記憶體配置器的擴張。取最快而不是中位數：別的程式只會讓 epoch 變長。
    正式訓練的第 1 個 epoch 也付了暖身的成本，所以估計值會比一路安靜跑完的 `total_seconds` 略低一點。
    """
    with bench_checkpoint_dir():
        summary = run_recipe(recipe, split, device, epochs=WARMUP_EPOCHS + TIMED_EPOCHS)
    epochs = [float(seconds) for seconds in summary["epoch_seconds"]]
    timed = epochs[WARMUP_EPOCHS:]
    fastest = min(timed)
    return {
        "warmup_epochs": WARMUP_EPOCHS,
        "timed_epochs": TIMED_EPOCHS,
        "budget_epochs": recipe.budget_epochs,
        "steps_per_epoch": summary["steps_per_epoch"],
        "epoch_seconds": epochs,
        "fastest_epoch_seconds": fastest,
        "median_epoch_seconds": statistics.median(timed),
        "estimated_train_seconds": fastest * recipe.budget_epochs,
        "peak_vram_bytes": summary.get("peak_vram_bytes"),
    }


# --------------------------------------------------------------------------------------
# 子行程（--run 開的）
# --------------------------------------------------------------------------------------


def worker_flops(names: list[str], profile: Profile, device: torch.device, *, smoke: bool, split: Split | None = None) -> int:
    """缺 FLOPs 紀錄的配方逐一計數並寫紀錄；已有的跳過（永不覆寫）。FLOPs 與負載無關，不需要錨點。"""
    split = split if split is not None else load_split("train", device=device)
    for name in names:
        path = flops_path(name)
        if path.exists():
            print(f"  跳過 {name}：{path} 已存在")
            continue
        start = utc_timestamp()
        recipe = build_recipe(name, profile, device, smoke=smoke)
        record = count_recipe_flops(recipe, split, device)
        record["metadata"] = metadata_block(start_timestamp=start, config=recipe.profile, seeds={"train": BENCH_TRAIN_SEED})
        print(
            f"  {name:36s} {record['gflops_per_step']:12.3f} GFLOPs／步　訓練 {record['train_flops'] / 1e15:10.4f} PFLOPs",
            flush=True,
        )
        if smoke:
            print("  smoke 模式：不寫入")
        else:
            write_json(path, record)
        del recipe
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


def worker_time(
    name: str, out: Path, batch_id: str, profile: Profile, device: torch.device, *, smoke: bool, split: Split | None = None
) -> int:
    """量一個配方，紀錄寫到暫存路徑 `out`；主行程在前後錨點都通過之後才搬進 `results/train_cost/timing/`。"""
    start = utc_timestamp()
    split = split if split is not None else load_split("train", device=device)
    recipe = build_recipe(name, profile, device, smoke=smoke)
    measured = time_recipe(recipe, split, device)
    record = {
        "recipe": name,
        "family": recipe.family,
        "batch_id": batch_id,
        **measured,
        "metadata": metadata_block(start_timestamp=start, config=recipe.profile, seeds={"train": BENCH_TRAIN_SEED}),
    }
    write_json(out, record)
    epochs = "、".join(f"{seconds:.2f}" for seconds in measured["epoch_seconds"])
    print(
        f"{name}：最快的計時 epoch {measured['fastest_epoch_seconds']:.2f} 秒，估計 {measured['estimated_train_seconds']:.0f} 秒"
        f"（各 epoch {epochs} 秒，第一個是暖身）",
        flush=True,
    )
    return 0


def launch_worker(args: list[str], smoke: bool) -> int:
    """新的子行程跑一個內部模式：一個配方的 CUDA 狀態不帶進下一個配方的計時。"""
    return subprocess.run([sys.executable, str(SCRIPT), *args, *(["--smoke"] if smoke else [])], check=False).returncode


def gpu_snapshot() -> dict | None:
    """`nvidia-smi` 的一列 GPU 狀態；沒有 nvidia-smi 就回 None。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(GPU_QUERY)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    values = [value.strip() for value in lines[0].split(",")] if lines else []
    return dict(zip(GPU_QUERY, values)) if len(values) == len(GPU_QUERY) else None


# --------------------------------------------------------------------------------------
# 模式
# --------------------------------------------------------------------------------------


def check_anchors(staged: dict[tuple[str, str], dict], references: dict[str, dict | None]) -> tuple[bool, dict]:
    """每個錨點在批次前後各一次：最快的計時 epoch 對參考值的相對偏差；任何一次超出 ±10 % 或量不到就不通過。"""
    passed = True
    report = {}
    for name in ANCHORS:
        reference = references.get(name)
        entry: dict = {"reference": reference}
        for role in ("before", "after"):
            record = staged.get((role, name))
            fastest = None if record is None else record["fastest_epoch_seconds"]
            deviation = None
            if fastest is not None and reference is not None:
                deviation = fastest / reference["reference_epoch_seconds"] - 1.0
            entry[role] = {"fastest_epoch_seconds": fastest, "deviation": deviation}
            passed = passed and deviation is not None and abs(deviation) <= ANCHOR_TOLERANCE
        report[name] = entry
    return passed, report


def timing_jobs(missing: list[str]) -> list[tuple[str, str]]:
    """一批短跑的順序：錨點、缺量測紀錄的配方（錨點不重複）、再一次錨點。"""
    return (
        [("before", name) for name in ANCHORS]
        + [("recipe", name) for name in missing if name not in ANCHORS]
        + [("after", name) for name in ANCHORS]
    )


def do_run(
    names: list[str],
    profile: Profile,
    *,
    smoke: bool,
    launch: Callable[[list[str]], int] | None = None,
    references: dict[str, dict | None] | None = None,
) -> int:
    """先補 FLOPs 紀錄，再跑一批前後有錨點的短跑；錨點都通過才把暫存的量測紀錄搬進 `results/train_cost/`。"""
    launch = launch if launch is not None else (lambda args: launch_worker(args, smoke))
    start = utc_timestamp()
    failures: list[str] = []

    missing_flops = [name for name in names if not flops_path(name).exists()]
    print(f"訓練 FLOPs：缺 {len(missing_flops)} 份", flush=True)
    if missing_flops and launch(["--worker-flops", *missing_flops]) != 0:
        failures.append("flops")

    missing_timing = [name for name in names if not timing_path(name).exists()]
    print(f"\n受控短跑：缺 {len(missing_timing)} 份", flush=True)
    if not missing_timing:
        return 1 if failures else 0
    references = references if references is not None else {name: recorded_reference(name) for name in ANCHORS}
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging = Path(tempfile.mkdtemp(prefix=f"genlab_train_cost_{batch_id}_", dir=STAGING_ROOT))
    jobs = timing_jobs(missing_timing)
    gpu_before = gpu_snapshot()
    print(f"批次 {batch_id}：{len(jobs)} 次短跑，暫存目錄 {staging}")
    print(f"GPU（開始前）：{gpu_before}", flush=True)

    staged: dict[tuple[str, str], dict] = {}
    for index, (role, name) in enumerate(jobs, start=1):
        out = staging / f"{index:02d}_{role}_{name}.json"
        print(f"\n===== [{index}/{len(jobs)}] {name}（{ROLE_TEXT[role]}）=====", flush=True)
        code = launch(["--worker-time", name, "--out", str(out), "--batch-id", batch_id])
        if code != 0 or not out.exists():
            print(f"{name} 以 {code} 結束，沒有紀錄")
            failures.append(f"{role}:{name}")
            continue
        staged[(role, name)] = read_json(out)
    gpu_after = gpu_snapshot()
    print(f"\nGPU（結束後）：{gpu_after}")

    passed, anchors = check_anchors(staged, references)
    print("\n=== 錨點 ===")
    for name, entry in anchors.items():
        reference = entry["reference"]
        parts = [f"參考 {'無紀錄' if reference is None else format(reference['reference_epoch_seconds'], '.2f') + ' 秒'}"]
        for role, word in (("before", "前"), ("after", "後")):
            fastest, deviation = entry[role]["fastest_epoch_seconds"], entry[role]["deviation"]
            parts.append(word + " " + ("—" if fastest is None else f"{fastest:.2f} 秒") + ("" if deviation is None else f"（{deviation:+.1%}）"))
        print(f"  {name:20s} " + "　".join(parts))
    if not passed:
        print(f"\n錨點沒有全部落在 ±{ANCHOR_TOLERANCE:.0%} 之內：這一批不寫任何量測紀錄。暫存的紀錄留在 {staging}")
        return 1
    if smoke:
        print("\nsmoke 模式：錨點通過，不寫入")
        return 1 if failures else 0

    written = []
    for (role, name), record in staged.items():
        if role == "after" or name not in missing_timing:
            continue
        path = timing_path(name)
        if path.exists():
            print(f"  跳過 {name}：{path} 已存在")
            continue
        write_json(path, record)
        written.append(name)
    write_json(batch_path(batch_id), {
        "batch_id": batch_id,
        "order": [f"{role}:{name}" for role, name in jobs],
        "anchors": anchors,
        "tolerance": ANCHOR_TOLERANCE,
        "passed": passed,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    })
    shutil.rmtree(staging, ignore_errors=True)
    print(f"\n寫入 {len(written)} 份量測紀錄與 {batch_path(batch_id)}")
    for failure in failures:
        print(f"  失敗：{failure}")
    return 1 if failures else 0


def estimate_seconds(names: list[str]) -> dict:
    """依記錄的每 epoch 秒數估 `--run` 要多久（§2.4 第 2 條）；參考值取自受過干擾的紀錄時會高估。"""
    missing_flops = [name for name in names if not flops_path(name).exists()]
    missing_timing = [name for name in names if not timing_path(name).exists()]
    flops_seconds = SUBPROCESS_SECONDS + FLOPS_SECONDS_PER_RECIPE * len(missing_flops) if missing_flops else 0.0
    rows = []
    timing_seconds = 0.0
    for _, name in timing_jobs(missing_timing) if missing_timing else []:
        reference = recorded_reference(name)
        epochs = None if reference is None else (WARMUP_EPOCHS + TIMED_EPOCHS) * reference["reference_epoch_seconds"]
        seconds = SUBPROCESS_SECONDS + (epochs or 0.0)
        rows.append((name, reference, seconds))
        timing_seconds += seconds
    return {
        "missing_flops": missing_flops,
        "missing_timing": missing_timing,
        "flops_seconds": flops_seconds,
        "timing_rows": rows,
        "timing_seconds": timing_seconds,
    }


def do_dry_run(names: list[str]) -> int:
    estimate = estimate_seconds(names)
    print(f"FLOPs 計數：缺 {len(estimate['missing_flops'])} 份，約 {estimate['flops_seconds'] / 60:.1f} 分")
    print(f"受控短跑：缺 {len(estimate['missing_timing'])} 份，一批 {len(estimate['timing_rows'])} 次（含前後錨點）")
    for name, reference, seconds in estimate["timing_rows"]:
        basis = "無紀錄，只算子行程" if reference is None else f"記錄的參考 epoch {reference['reference_epoch_seconds']:.2f} 秒"
        print(f"  {name:36s} {seconds / 60:5.1f} 分（{basis}）")
    total = estimate["flops_seconds"] + estimate["timing_seconds"]
    print(f"\n合計約 **{total / 3600:.2f} GPU-小時**（{total / 60:.0f} 分）")
    return 0


def do_list(names: list[str]) -> int:
    print(f"{'配方':34s} {'家族':10s} {'FLOPs':>6s} {'量測':>6s}  記錄的參考 epoch")
    for name in names:
        reference = recorded_reference(name)
        print(
            f"{name:36s} {registry.spec(name).family:10s} {'有' if flops_path(name).exists() else '—':>6s}"
            f" {'有' if timing_path(name).exists() else '—':>6s}  "
            + ("—" if reference is None else f"{reference['reference_epoch_seconds']:.2f} 秒")
        )
    flops = sum(flops_path(name).exists() for name in names)
    timing = sum(timing_path(name).exists() for name in names)
    print(f"\n共 {len(names)} 個配方：FLOPs 紀錄 {flops} 份、量測紀錄 {timing} 份")
    return 0


def do_missing(names: list[str]) -> int:
    """列出缺口；完整時什麼都不印（與 `run_matrix.py --missing` 同一個驗收慣例）。"""
    for name in names:
        if not flops_path(name).exists():
            print(f"flops\t{name}")
        if not timing_path(name).exists():
            print(f"timing\t{name}")
    return 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="每個有訓練的配方的訓練 FLOPs 與受控短跑量測（plan.md §4.7 第 5 項，Phase 10）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="列出每個配方與它的紀錄")
    mode.add_argument("--dry-run", action="store_true", help="依記錄的每 epoch 秒數估時（§2.4 第 2 條）")
    mode.add_argument("--run", action="store_true", help="補齊缺的紀錄：先數 FLOPs，再跑一批前後有錨點的短跑")
    mode.add_argument("--missing", action="store_true", help="列出缺口；完整時什麼都不印")
    # 內部模式：`--run` 開的子行程
    mode.add_argument("--worker-flops", nargs="+", metavar="RECIPE", help=argparse.SUPPRESS)
    mode.add_argument("--worker-time", metavar="RECIPE", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch-id", help=argparse.SUPPRESS)
    parser.add_argument("--filter", default=None, help="以 glob 篩選配方名，例如 'cgan_*'")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    profile = get_profile(args.smoke)
    names = select(registry.trained_recipes(), args.filter)
    if args.missing:
        return do_missing(names)
    workers = [*(args.worker_flops or []), *([args.worker_time] if args.worker_time else [])]
    unknown = sorted(set(workers) - set(registry.trained_recipes()))
    if unknown:
        parser.error(f"不是配方：{unknown}")
    if args.worker_time is not None and (args.out is None or args.batch_id is None):
        parser.error("--worker-time 要同時給 --out 與 --batch-id")

    print("=== 設定 ===")
    print(f"argv     : {' '.join(sys.argv)}")
    print(f"profile  : {profile.name}")
    if workers:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device   : {device}")
        print()
        if args.worker_flops is not None:
            return worker_flops(args.worker_flops, profile, device, smoke=args.smoke)
        return worker_time(args.worker_time, args.out, args.batch_id, profile, device, smoke=args.smoke)
    print(f"配方     : {len(names)}" + (f"（--filter {args.filter}）" if args.filter else ""))
    print(f"output   : {TRAIN_COST_DIR}")
    print(f"FLOPs    : 訓練函式跑 {FLOPS_STEPS[0]} 步與 {FLOPS_STEPS[1]} 步取差")
    print(f"短跑     : 暖身 {WARMUP_EPOCHS} + 計時 {TIMED_EPOCHS} 個 epoch；錨點 {'、'.join(ANCHORS)}，容差 ±{ANCHOR_TOLERANCE:.0%}")
    print()
    if args.list:
        return do_list(names)
    if args.dry_run:
        return do_dry_run(names)
    return do_run(names, profile, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
