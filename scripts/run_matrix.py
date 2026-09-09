# 跑完 §6 的整個矩陣（plan.md §3.4、§5 Phase 6 任務 1）。
"""矩陣的執行器：列出、估時、執行、盤點缺口。

這支腳本自己**不算任何指標**。它只決定「哪一格該跑」，然後把每一格交給
`scripts/evaluate.py` 去跑。分開的理由有三個：

一、**可續跑**（§2.4 第 3 條）。矩陣要跑幾十個小時，中途一定會被打斷。
每一格是一個獨立的子行程，完成的判準是「`results/cells/{id}.json` 存在」——
一個檔案系統上的事實，不是記憶體裡的狀態。重跑時已完成的格位直接跳過。

二、**隔離**。97 格連續跑在同一個行程裡，CUDA 的記憶體碎片與任何全域狀態都會累積，
而第 80 格才 OOM 的話沒有人分得出是矩陣的問題還是那一格的問題。
每格一個乾淨的行程，代價是每格約五秒的直譯器與 torch 匯入——在幾十小時裡可以忽略。

三、**紀錄**。每一格的完整輸出（設定、種子、進度、結果）就是它自己的那一段 stdout。

**永不覆寫**（§3.4）：沒有 overwrite 模式。要重算一格，依 §2.4 第 3 條先在一個說明理由的
commit 裡刪掉它的 JSON 與生成集合。
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile
from genlab.diffusion.schedule import NoiseSchedule
from genlab.generate import balanced_labels, generated_is_stale, generated_paths, generated_root
from genlab.matrix import Cell, build_matrix
from genlab.training import CHECKPOINT_DIR
from genlab.utils import read_json, setup_runtime

CELLS_DIR = Path("results/cells")
EVALUATE = Path(__file__).resolve().parent / "evaluate.py"


def checkpoint_path(cell: Cell, smoke: bool) -> Path:
    prefix = "smoke_" if smoke else ""
    return CHECKPOINT_DIR / f"{prefix}{cell.model}_s{cell.train_seed}.pt"


def cell_json(cell: Cell) -> Path:
    return CELLS_DIR / f"{cell.cell_id}.json"


def status(cell: Cell, smoke: bool) -> dict:
    """一格的現況。全部由檔案系統決定，不靠任何記憶體裡的狀態。"""
    path = cell_json(cell)
    done = path.exists()
    valid = None
    if done:
        try:
            valid = bool(read_json(path).get("valid"))
        except (ValueError, OSError):
            valid = False
    # 生成集合的位置必須與 `evaluate.py` 寫進去的地方一致——冒煙模式寫在
    # `generated/smoke/`（`-61`），這裡寫死正式目錄的話 `--smoke` 會去看錯的地方。
    root = generated_root(smoke)
    pt_path, _ = generated_paths(cell.cell_id, root=root)
    return {
        "cell": cell,
        "done": done,
        "valid": valid,
        "checkpoint": checkpoint_path(cell, smoke).exists(),
        "generated": pt_path.exists(),
        "stale": pt_path.exists() and generated_is_stale(cell.cell_id, root=root),
    }


def is_missing(row: dict) -> bool:
    """§4.8：沒有 JSON 的、以及 `valid` 為 false 的，都算缺口。

    無效的格位保留它的 JSON 與指標，但 `aggregate.py` 會把它排除在每張表與每張圖之外，
    所以它與「還沒跑」在盤點上是同一件事：矩陣還不完整。
    """
    return (not row["done"]) or row["valid"] is False


def select(cells: list[Cell], pattern: str | None) -> list[Cell]:
    if pattern is None:
        return cells
    return [c for c in cells if fnmatch.fnmatch(c.cell_id, pattern)]


def families(cells: list[Cell]) -> dict[tuple[str, str], list[Cell]]:
    """依 (模型, 取樣器) 分組。ETA 逐家族印，因為同一個家族共用一份權重與一個速率。"""
    grouped: dict[tuple[str, str], list[Cell]] = {}
    for cell in cells:
        grouped.setdefault((cell.model, cell.sampler), []).append(cell)
    return grouped


# --------------------------------------------------------------------------------------
# --list / --missing
# --------------------------------------------------------------------------------------


def do_list(cells: list[Cell], smoke: bool) -> int:
    rows = [status(cell, smoke) for cell in cells]
    print(f"{'cell_id':44s} {'軸向':>6s} {'NFE':>5s} {'JSON':>6s} {'生成集':>8s} {'權重':>5s}")
    for row in rows:
        cell = row["cell"]
        done = "有效" if row["valid"] else ("無效" if row["done"] else "—")
        gen = ("過期" if row["stale"] else "有") if row["generated"] else "—"
        print(
            f"{cell.cell_id:44s} {cell.axis:>6s} {cell.nfe:5d} {done:>6s} {gen:>8s} "
            f"{'有' if row['checkpoint'] else '—':>5s}"
        )
    pending = sum(1 for row in rows if is_missing(row))
    print(f"\n共 {len(rows)} 格，待處理 {pending} 格")
    return 0


def do_missing(cells: list[Cell], smoke: bool) -> int:
    """驗收條件之一是這個指令**什麼都不印**（§5 Phase 6）。"""
    for cell in cells:
        row = status(cell, smoke)
        if is_missing(row):
            reason = "無效" if row["done"] else ("缺權重" if not row["checkpoint"] else "未評估")
            print(f"{cell.cell_id}\t{reason}")
    return 0


# --------------------------------------------------------------------------------------
# --dry-run
# --------------------------------------------------------------------------------------


def time_one_batch(cell: Cell, profile, device: torch.device) -> float:
    """量一個家族的每-影像-每-NFE 秒數：跑**一批**協定批次大小的生成。

    為什麼不整格跑：一格是 10,000 張，光是兩個 ancestral 家族就要好幾個小時，
    而這個估時的用途正是決定要不要花那幾十個小時。一批（協定的 `generation_batch`）
    是十分之一格，而且是**在協定的批次大小上**量的——`-14` 實測批次大小會影響
    每張影像的吞吐量（batch 250 比 1000 快 20%），所以縮小批次來估時會系統性地偏掉。

    回傳秒／影像／NFE。同一個家族的其他格位用這個速率乘上自己的 NFE 換算。
    """
    # 這裡不能匯入 evaluate.py 的 build_sampler：那會把整支腳本的匯入鏈拉進來。
    # 估時只需要跑取樣器，所以直接建模型與取樣器。
    from genlab.diffusion.ddim import ddim_sample
    from genlab.diffusion.ddpm import ancestral_sample
    from genlab.diffusion.flow import euler_sample
    from genlab.diffusion.latent import load_latent_wrapper
    from genlab.nn.dit import DiT
    from genlab.nn.unet import UNet
    from genlab.config import replace as replace_config
    from genlab.training import load_ema_model

    schedule = NoiseSchedule(profile.schedule, device=device)
    wrapper = None
    if cell.model == "ddpm_unet_latent":
        wrapper = load_latent_wrapper(CHECKPOINT_DIR / "ae_s0.pt", profile.ae, device)
        z = profile.ae.z_channels
        network = UNet(replace_config(profile.unet, in_channels=z, out_channels=z))
        shape = (profile.evaluation.generation_batch, *wrapper.latent_shape)
    elif cell.model == "ddpm_dit_pixel":
        network = DiT(profile.dit)
        shape = (profile.evaluation.generation_batch, profile.unet.in_channels, 28, 28)
    else:
        network = UNet(profile.unet)
        shape = (profile.evaluation.generation_batch, profile.unet.in_channels, 28, 28)

    model = load_ema_model(network, checkpoint_path(cell, profile.smoke), device)
    labels = balanced_labels(shape[0] // 10, device)
    generator = torch.Generator(device=device).manual_seed(cell.gen_seed)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    if cell.sampler == "ancestral":
        ancestral_sample(model, schedule, shape, labels, w=cell.w, generator=generator, device=device)
    elif cell.sampler == "ddim":
        ddim_sample(model, schedule, shape, labels, steps=cell.steps, w=cell.w,
                    generator=generator, device=device)
    else:
        euler_sample(model, shape, labels, steps=cell.steps, w=cell.w,
                     generator=generator, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return seconds / (shape[0] * cell.nfe)


def do_dry_run(cells: list[Cell], profile, device: torch.device) -> int:
    """§2.4 第 2 條的成本閘門要的那份 ETA。"""
    rows = [status(cell, profile.smoke) for cell in cells]
    pending = [row["cell"] for row in rows if is_missing(row)]
    no_checkpoint = sorted({
        checkpoint_path(row["cell"], profile.smoke).name
        for row in rows if is_missing(row) and not row["checkpoint"]
    })

    print("=== 現況 ===")
    print(f"矩陣 {len(cells)} 格，已完成 {len(cells) - len(pending)} 格，待處理 {len(pending)} 格")
    print(f"生成集合已存在 {sum(1 for row in rows if row['generated'])} 份"
          f"（其中 {sum(1 for row in rows if row['stale'])} 份的 commit 已過期，視同缺少）")
    if no_checkpoint:
        print(f"缺少的權重（要先訓練）：{', '.join(no_checkpoint)}")

    per_image = profile.evaluation.images_per_class * 10
    print(f"\n=== 估時（每個家族量一批 {profile.evaluation.generation_batch} 張再外推）===")
    total = 0.0
    for key, group in families(cells).items():
        representative = max(group, key=lambda c: c.nfe)
        if not checkpoint_path(representative, profile.smoke).exists():
            print(f"{key[0]}-{key[1]:<10s} 缺權重，跳過估時")
            continue
        rate = time_one_batch(representative, profile, device)
        outstanding = [c for c in group if is_missing(status(c, profile.smoke))]
        seconds = sum(rate * per_image * c.nfe for c in outstanding)
        total += seconds
        print(
            f"{key[0]}-{key[1]:<10s} {rate * 1e6:7.2f} µs/影像/NFE"
            f"　待處理 {len(outstanding):3d} 格　{seconds / 3600:6.2f} GPU-小時"
        )

    print(f"\n生成合計 **{total / 3600:.1f} GPU-小時**")
    print(f"每格的評估（TSTR、FD、PRDC、記憶化）另計，實測約 40 秒："
          f"{len(pending) * 40 / 3600:.1f} GPU-小時")
    print(f"總計約 **{(total + len(pending) * 40) / 3600:.1f} GPU-小時**")
    print("\n依 §2.4 第 2 條，把這個數字寫進 CHANGELOG 之後要另外取得成本許可才能 --run。")
    return 0


# --------------------------------------------------------------------------------------
# --run
# --------------------------------------------------------------------------------------


def do_run(cells: list[Cell], profile, extra: list[str]) -> int:
    rows = [status(cell, profile.smoke) for cell in cells]
    pending = [row for row in rows if is_missing(row)]
    ready = [row for row in pending if row["checkpoint"]]
    blocked = [row for row in pending if not row["checkpoint"]]

    print(f"待處理 {len(pending)} 格，其中 {len(ready)} 格可跑、{len(blocked)} 格缺權重")
    for row in blocked:
        print(f"  跳過 {row['cell'].cell_id}：缺 {checkpoint_path(row['cell'], profile.smoke)}")

    started = time.perf_counter()
    failures: list[str] = []
    for index, row in enumerate(ready, start=1):
        cell_id = row["cell"].cell_id
        elapsed = time.perf_counter() - started
        print(f"\n===== [{index}/{len(ready)}] {cell_id}　已用 {elapsed / 3600:.2f} 小時 =====")
        result = subprocess.run(
            [sys.executable, str(EVALUATE), "--cell", cell_id, *extra],
            check=False,
        )
        if result.returncode != 0:
            # 不中止整批：一格失敗常常是那一格的問題（例如缺權重），
            # 而中止會讓後面幾十小時的工作白白等在那裡。最後統一回報並以非零退出。
            print(f"格位 {cell_id} 以 {result.returncode} 結束")
            failures.append(cell_id)

    total = time.perf_counter() - started
    print(f"\n=== 完成 ===")
    print(f"跑了 {len(ready)} 格，失敗 {len(failures)} 格，合計 {total / 3600:.2f} GPU-小時")
    for cell_id in failures:
        print(f"  失敗：{cell_id}")
    return 1 if failures else 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="執行 §6 的實驗矩陣")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="列出每一格與它的現況")
    mode.add_argument("--dry-run", action="store_true", help="估時並印出 ETA（§2.4 第 2 條）")
    mode.add_argument("--run", action="store_true", help="逐格執行，已完成的跳過")
    mode.add_argument("--missing", action="store_true", help="列出缺口；完整時什麼都不印")
    parser.add_argument("--filter", default=None, help="以 glob 篩選 cell_id，例如 'ddpm_dit_*'")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cells = select(build_matrix(profile.evaluation), args.filter)

    if not args.missing:
        print("=== 設定 ===")
        print(f"argv    : {' '.join(sys.argv)}")
        print(f"profile : {profile.name}")
        print(f"device  : {device}")
        print(f"格位    : {len(cells)}" + (f"（篩選 {args.filter}）" if args.filter else ""))
        print()

    if args.list:
        return do_list(cells, profile.smoke)
    if args.missing:
        return do_missing(cells, profile.smoke)
    if args.dry_run:
        return do_dry_run(cells, profile, device)
    return do_run(cells, profile, ["--smoke"] if args.smoke else [])


if __name__ == "__main__":
    raise SystemExit(main())
