# 新取樣器的實作檢核（plan.md §4.9 的 Phase 18 段、§5 Phase 18 任務 5）。
"""Phase 18 的三個取樣器（`ddimmid`、`ddimflow`、`midflow`）的格位開跑之前執行一次。

用種子 0 的基準網路、250 張影像、同一批初始雜訊，把它們在矩陣裡用到的每一個步數與兩個 w 各取樣一次，
與 `ddimmid` 100 步的參考解比三條判準（定義與界線在 `eval/sampler_check.py`）：相鄰像素差不高於參考解的 1.02 倍、
初始雜訊的係數不高於 +0.01、二階的誤差低於同格點同呼叫次數的一階。

取樣走的是 `registry.diffusion_sampler`，與矩陣的格位同一條路：檢核過的就是之後要跑的那份實作。
紀錄寫到 `results/phase18/sampler_check.json`，永不覆寫（§2.4 第 3 條）；任何一條不過就以非零結束，那個取樣器的格位不跑。

    uv run python ../../scripts/sampler_check.py [--smoke]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile, run_marker
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import sampler_check as sc
from genlab.generate import balanced_labels
from genlab.matrix import Cell, build_matrix
from genlab.utils import PHASE18_DIR, derive_seed, metadata_block, setup_runtime, utc_timestamp, write_json

RECORD = PHASE18_DIR / "sampler_check.json"
# 冒煙設定的 T 只有 50：參考解與要檢的步數都取小的，只走一遍流程，不寫紀錄。
SMOKE_REFERENCE_STEPS = 20
SMOKE_STEPS = {"ddimmid": 5, "ddimflow": 10, "midflow": 5}


@torch.no_grad()
def sample(case: sc.Case, network, schedule: NoiseSchedule, shape: tuple[int, ...], labels: torch.Tensor, seed: int,
           device) -> torch.Tensor:  # noqa: ANN001
    """一個情形的樣本（取樣器的原始輸出，不量化）。每次都用同一個種子重開 generator，所以每個情形的初始雜訊相同。"""
    cell = Cell(sc.MODEL, case.sampler, case.steps, case.w, sc.TRAIN_SEED)
    sampler = registry.diffusion_sampler(cell, network, schedule)
    generator = torch.Generator(device=device).manual_seed(seed)
    return sampler(shape=shape, labels=labels, w=case.w, generator=generator, device=device)


def run_check(network, schedule: NoiseSchedule, sample_shape: tuple[int, ...], case_list: list[sc.Case], reference_steps: int,
              per_class: int, seed: int, device) -> dict:  # noqa: ANN001
    """把每個情形量一遍，回傳紀錄（不寫檔）。同一個 w 的參考解與一階的對照只取樣一次。"""
    labels = balanced_labels(per_class, device)
    shape = (int(labels.shape[0]), *sample_shape)
    # 取樣器抽初始雜訊的那一行就是這一行（`ddim_sample`、`ddim_midpoint_sample`）；同一個種子、同樣的引數，得到同一個張量。
    noise = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed), device=device, dtype=torch.float32)
    samples: dict[sc.Case, torch.Tensor] = {}

    def get(case: sc.Case) -> torch.Tensor:
        if case not in samples:
            samples[case] = sample(case, network, schedule, shape, labels, seed, device)
        return samples[case]

    rows = []
    for case in case_list:
        solution = get(sc.reference(case.w, reference_steps))
        images = get(case)
        first_order = sc.partner(case)
        partner_error = None if first_order is None else sc.rms_difference(get(first_order), solution)
        neighbour, reference_neighbour = sc.neighbour_rms(images), sc.neighbour_rms(solution)
        coefficient, error = sc.noise_coefficient(images, solution, noise), sc.rms_difference(images, solution)
        rows.append({
            "sampler": case.sampler, "steps": case.steps, "w": case.w,
            "nfe": Cell(sc.MODEL, case.sampler, case.steps, case.w, sc.TRAIN_SEED).nfe,
            "finite": bool(torch.isfinite(images).all()),
            "neighbour_rms": neighbour, "reference_neighbour_rms": reference_neighbour,
            "neighbour_ratio": neighbour / reference_neighbour if reference_neighbour else None,
            "noise_coefficient": coefficient, "rms_difference": error,
            "first_order": None if first_order is None else
            {"sampler": first_order.sampler, "steps": first_order.steps, "rms_difference": partner_error},
            **sc.verdict(neighbour, reference_neighbour, coefficient, error, partner_error),
        })
    return {
        "model": sc.MODEL, "train_seed": sc.TRAIN_SEED, "images": int(labels.shape[0]), "seed": seed, "seed_key": sc.SEED_KEY,
        "reference": {"sampler": sc.REFERENCE_SAMPLER, "steps": reference_steps},
        "bounds": {"neighbour_ratio": sc.NEIGHBOUR_BOUND, "noise_coefficient": sc.NOISE_BOUND},
        "cases": rows, "passed": all(row["passed"] for row in rows),
    }


def print_rows(record: dict) -> None:
    mark = {True: "過", False: "不過", None: "—"}
    print(f"{'情形':<16s} {'NFE':>4s} {'相鄰像素差':>10s} {'÷ 參考解':>8s} {'雜訊係數':>9s} {'誤差':>8s} {'一階的誤差':>10s}  判準（高頻／雜訊／階數）")
    for row in record["cases"]:
        first = row["first_order"]
        partner = f"{first['rms_difference']:.4f}" if first else "—"
        print(f"{row['sampler'] + str(row['steps']) + ' w=' + format(row['w'], 'g'):<16s} {row['nfe']:>4d} {row['neighbour_rms']:>10.4f} "
              f"{row['neighbour_ratio']:>8.3f} {row['noise_coefficient']:>+9.4f} {row['rms_difference']:>8.4f} {partner:>10s}  "
              f"{mark[row['neighbour']]}／{mark[row['noise']]}／{mark[row['order']]}{'' if row['passed'] else '　← 不通過'}")


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="Phase 18 三個取樣器的實作檢核")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    marker = run_marker()
    if not args.smoke and (marker.dataset, marker.study) != ("cifar10", "primary"):
        raise SystemExit("sampler_check.py 只在 runs/cifar10_primary/ 執行（plan.md §3.4）；冒煙測試加 --smoke")
    if not args.smoke and RECORD.exists():
        raise SystemExit(f"{RECORD} 已存在；依 §2.4 第 3 條，重做前要先在一個說明理由的 commit 裡刪除它")

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = registry.load_trained(sc.MODEL, sc.TRAIN_SEED, profile, device, args.smoke)
    schedule = NoiseSchedule(loaded.profile.schedule, device=device)
    ws = (1.0, float(profile.evaluation.w_main))
    if args.smoke:
        case_list = [sc.Case(sampler, steps, w) for sampler, steps in SMOKE_STEPS.items() for w in ws]
        reference_steps, per_class = SMOKE_REFERENCE_STEPS, profile.evaluation.images_per_class
    else:
        case_list = sc.cases(build_matrix(profile.evaluation), ws)
        reference_steps, per_class = sc.REFERENCE_STEPS, sc.IMAGES_PER_CLASS

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")
    print(f"network : {registry.checkpoint_path(sc.MODEL, sc.TRAIN_SEED, args.smoke)}")
    print(f"cases   : {len(case_list)} 個，參考解 {sc.REFERENCE_SAMPLER}{reference_steps}，每類 {per_class} 張")

    start = utc_timestamp()
    begin = time.perf_counter()
    record = run_check(loaded.network, schedule, registry.sample_shape(loaded), case_list, reference_steps, per_class,
                       derive_seed(sc.SEED_KEY), device)
    print("\n=== 結果 ===")
    print_rows(record)
    print(f"\n{'全部通過' if record['passed'] else '有情形不通過：那個取樣器的格位不跑（§4.9）'}　{time.perf_counter() - begin:.0f} 秒")
    if args.smoke:
        print("smoke 模式：不寫入紀錄")
        return 0
    record["metadata"] = metadata_block(start_timestamp=start, config=loaded.profile,
                                        seeds={"train": sc.TRAIN_SEED, "gen": record["seed"], "tstr": None, "fit": None},
                                        checkpoint=registry.checkpoint_path(sc.MODEL, sc.TRAIN_SEED, args.smoke))
    write_json(RECORD, record)
    print(f"已寫入 {RECORD}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
