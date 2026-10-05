# DiT 的引導分支診斷（plan.md §4.7 第 9 項 (c)、§3.4，Phase 17）：分支的內積紀錄與分支交換的集合。
"""矩陣外的量測：不訓練任何網路，用主資料集目錄已有的 `ddpm_unet_pixel` 與 `ddpm_dit_pixel` 權重（各三個種子）。

三種單位，依這個順序執行：

1. 分支的內積紀錄（`results/phase17/dit_guidance/branches/`）：`real.json` 是真實測試影像加噪後的點，
   `trajectory_{model}_s{seed}_w{w}.json` 是每個網路自己的 DDIM-50 取樣軌跡上的點。
2. 對照集合：條件分支與無條件分支來自同骨幹、不同種子的兩個網路。
3. 跨骨幹的交換集合。**只在對照通過有效性規則的 w 上跑**：對照若已經離開純模型太遠，交換就不能判讀。

集合存在 `generated/phase17/`，評分紀錄在 `results/phase17/dit_guidance/swaps/`，用的是與格位相同的函式
（TSTR、TRTS、FD、PRDC；不含記憶化）。紀錄永不覆寫（§2.4 第 3 條）：有紀錄的單位一律跳過。

    uv run python ../../scripts/dit_guidance.py --list | --dry-run | --run | --missing [--filter GLOB] [--smoke]
"""

from __future__ import annotations

import argparse
import fnmatch
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile, run_marker
from genlab.data import Split, load_split
from genlab.diffusion.cfg import BranchSwap
from genlab.diffusion.ddim import ddim_sample, ddim_timesteps
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import guidance_branches as gb
from genlab.eval.classifier_metrics import load_judge, trts, tstr
from genlab.eval.report import feature_metrics
from genlab.generate import (
    balanced_labels,
    generate_set,
    generated_is_stale,
    generated_paths,
    generated_root,
    load_generated,
    save_generated,
)
from genlab.matrix import TRAIN_SEEDS, format_knob_value
from genlab.training import CHECKPOINT_DIR
from genlab.utils import (
    CELLS_DIR,
    DIT_GUIDANCE_DIR,
    derive_seed,
    metadata_block,
    read_json,
    setup_runtime,
    utc_timestamp,
    write_json,
)

BRANCHES_DIR = DIT_GUIDANCE_DIR / "branches"
SWAPS_DIR = DIT_GUIDANCE_DIR / "swaps"
# 每組評估的估時（TSTR 的分類器訓練為主）；dry run 用，實際值由已完成的紀錄看。
EVALUATION_SECONDS = 15.0


class Unit(NamedTuple):
    """一個可以單獨執行、單獨有紀錄的單位。`kind`：real、trajectory、control、cross。

    用 NamedTuple 而不是 dataclass：測試以 importlib 直接載入這支腳本、不登記進 `sys.modules`，
    而 dataclass 在處理字串形式的型別註記時會去那裡找模組。
    """

    name: str
    kind: str
    record: Path
    swap: gb.SwapSet | None = None
    backbone: str | None = None
    seed: int | None = None
    w: float | None = None


def sets_root(smoke: bool) -> Path:
    """交換集合放在 `generated/phase17/`：V2 與 `rescore.py` 讀的是 `generated/` 本身，不會撿到它們。"""
    return generated_root(smoke) / "phase17"


def all_units(seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[Unit]:
    units = [Unit("branches-real", "real", BRANCHES_DIR / "real.json")]
    for w in gb.SWAP_WS:
        for backbone, model in gb.BACKBONES.items():
            for seed in seeds:
                name = f"trajectory_{model}_s{seed}_w{format_knob_value(w)}"
                units.append(Unit(f"branches-{name}", "trajectory", BRANCHES_DIR / f"{name}.json",
                                  backbone=backbone, seed=seed, w=w))
    for swap in gb.swap_sets(seeds):
        units.append(Unit(swap.set_id, swap.kind, SWAPS_DIR / f"{swap.set_id}.json", swap=swap, w=swap.w))
    return units


def log_fd(record: dict) -> float:
    """判讀用的指標：ln FD（§4.7 第 9 項 (c)）。交換紀錄與格位 JSON 的 `features.fd` 是同一個欄位。"""
    return math.log(record["features"]["fd"])


def load_records(directory: Path) -> dict[str, dict]:
    return {path.stem: read_json(path) for path in sorted(directory.glob("*.json"))} if directory.exists() else {}


def current_validity(seeds: tuple[int, ...] = TRAIN_SEEDS) -> dict[float, bool | None]:
    """由已有的對照紀錄與純格位算每個 w 的有效性；對照還沒齊的 w 是 None。"""
    sets = gb.swap_sets(seeds)
    lambdas = gb.set_lambdas(sets, load_records(SWAPS_DIR), load_records(CELLS_DIR), log_fd, seeds)
    return gb.validity_by_w(sets, lambdas)


def status(unit: Unit, validity: dict[float, bool | None]) -> str:
    """done：有紀錄。withheld：跨骨幹而那個 w 的對照沒有通過。waiting：跨骨幹而對照還沒齊。missing：該跑而沒跑。"""
    if unit.record.exists():
        return "done"
    if unit.kind == "cross":
        valid = validity.get(unit.w)
        if valid is False:
            return "withheld"
        if valid is None:
            return "waiting"
    return "missing"


def select(units: list[Unit], pattern: str | None) -> list[Unit]:
    return units if pattern is None else [unit for unit in units if fnmatch.fnmatch(unit.name, pattern)]


# --------------------------------------------------------------------------------------
# 量測
# --------------------------------------------------------------------------------------


@torch.no_grad()
def branch_vectors(networks: list, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
    """每個網路的條件預測與無條件預測，順序與 `gb.branch_labels` 相同（網路在外、分支在內）。"""
    vectors = []
    for network in networks:
        null = torch.full_like(y, network.null_label_index)
        vectors += [network(x, t, y), network(x, t, null)]
    return vectors


def first_per_class(split: Split, per_class: int) -> Split:
    """每類的前 n 張（依索引）；不抽樣，所以哪幾張影像進了紀錄與任何種子無關。"""
    index = torch.cat([torch.nonzero(split.labels == c).reshape(-1)[:per_class] for c in range(10)])
    return Split(images=split.images[index], labels=split.labels[index])


@torch.no_grad()
def real_record(networks: list, labels: list[str], split: Split, schedule: NoiseSchedule, timesteps: tuple[int, ...],
                batch_size: int, device) -> dict:
    """真實影像加噪後的點上的內積紀錄。每張影像一個固定的雜訊，九個 t 共用；第 13 列是那個雜訊本身。"""
    order = labels + [gb.NOISE_LABEL]
    accumulators = {t: gb.GramAccumulator(order) for t in timesteps}
    seed = derive_seed("phase17|branches|real")
    generator = torch.Generator(device=device).manual_seed(seed)
    for start in range(0, split.images.shape[0], batch_size):
        x0 = split.images[start:start + batch_size].to(device)
        y = split.labels[start:start + batch_size].to(device)
        noise = torch.randn(x0.shape, generator=generator, device=device, dtype=x0.dtype)
        for t_value in timesteps:
            t = torch.full((x0.shape[0],), t_value, device=device, dtype=torch.int64)
            x_t = schedule.q_sample(x0, t, noise)
            accumulators[t_value].add(branch_vectors(networks, x_t, t, y) + [noise])
    return {"kind": "real", "labels": order, "timesteps": list(timesteps), "n_images": int(split.images.shape[0]),
            "seed": seed, "seed_key": "phase17|branches|real",
            "gram": {str(t): accumulators[t].matrix() for t in timesteps}}


@torch.no_grad()
def trajectory_record(network, networks: list, labels: list[str], schedule: NoiseSchedule, shape: tuple[int, ...],
                      per_class: int, steps: int, w: float, seed_key: str, batch_size: int, device) -> dict:
    """`network` 自己的 DDIM 軌跡上的點：取樣途中在幾個時間步留下狀態，再讓每個網路在同一個狀態上算兩個分支。

    `on_step(step, x)` 給的是「處理完 `step` 之後」的狀態，也就是序列裡下一個時間步的輸入；所以要記的是
    下一步落在目標上的那些呼叫。這樣不必知道 `guided_prediction` 怎麼把條件與無條件串成一批。
    """
    sequence = list(ddim_timesteps(schedule.num_timesteps, steps))
    targets = gb.nearest_timesteps(sequence)
    following = {sequence[i]: sequence[i + 1] for i in range(len(sequence) - 1)}
    accumulators = {t: gb.GramAccumulator(labels) for t in targets}
    seed = derive_seed(seed_key)
    generator = torch.Generator(device=device).manual_seed(seed)
    all_labels = balanced_labels(per_class, device)
    for start in range(0, all_labels.shape[0], batch_size):
        y = all_labels[start:start + batch_size]
        # 初始雜訊在這裡抽、再交給取樣器：序列的第一個時間步的狀態就是它，`on_step` 拿不到（T 很小的冒煙設定會用到）。
        x_init = torch.randn((y.shape[0], *shape), generator=generator, device=device, dtype=torch.float32)
        states: dict[int, torch.Tensor] = {sequence[0]: x_init} if sequence[0] in accumulators else {}

        def keep(step: int, x: torch.Tensor) -> None:
            if following.get(step) in accumulators:
                states[following[step]] = x.clone()

        ddim_sample(network, schedule, (y.shape[0], *shape), y, steps=steps, w=w, generator=generator, device=device,
                    x_init=x_init, on_step=keep)
        for t_value, x_t in states.items():
            t = torch.full((y.shape[0],), t_value, device=device, dtype=torch.int64)
            accumulators[t_value].add(branch_vectors(networks, x_t, t, y))
    return {"kind": "trajectory", "labels": labels, "timesteps": targets, "n_images": int(all_labels.shape[0]),
            "sampler": gb.SWAP_SAMPLER, "steps": steps, "w": w, "seed": seed, "seed_key": seed_key,
            "gram": {str(t): accumulators[t].matrix() for t in targets}}


def swap_sampler(cond_network, uncond_network, schedule: NoiseSchedule, steps: int):
    """`generate.SamplerFn` 形狀的 DDIM 取樣器，模型是 `BranchSwap`；取樣器與 `guided_prediction` 一行沒改。"""
    model = BranchSwap(cond_network, uncond_network)

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return ddim_sample(model, schedule, shape, labels, steps=steps, w=w, generator=generator, device=device)

    return sampler


def score_set(generated: Split, judge, real_test: Split, profile, seed: int, device) -> dict:
    """§4.7 第 1 到 3 項，與格位用的是同一組函式；記憶化不算（那一塊需要矩陣格位）。"""
    cfg = profile.evaluation
    generated = generated.to(device)
    tstr_block = tstr(generated, real_test, epochs=cfg.tstr_epochs, lr=cfg.tstr_lr, batch_size=cfg.tstr_batch_size,
                      seed=seed, device=device, cosine_decay=cfg.tstr_cosine_decay, config=profile.classifier)
    with torch.no_grad():
        features = feature_metrics(judge, generated, real_test, profile)
    return {"tstr": tstr_block, "trts": trts(judge, generated), "features": features}


# --------------------------------------------------------------------------------------
# 執行
# --------------------------------------------------------------------------------------


class Context:
    """一次執行共用的東西：profile、裝置、六個網路、排程；judge 與測試集用到才載入。"""

    def __init__(self, smoke: bool) -> None:
        self.smoke = smoke
        self.profile = get_profile(smoke)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.schedule = NoiseSchedule(self.profile.schedule, device=self.device)
        self.seeds = (TRAIN_SEEDS[0],) if smoke else TRAIN_SEEDS
        self.steps = min(gb.SWAP_STEPS, self.profile.schedule.num_timesteps)
        self._networks: dict[tuple[str, int], object] = {}
        self._judge = None
        self._test: Split | None = None

    def network(self, backbone: str, seed: int):
        key = (backbone, seed)
        if key not in self._networks:
            loaded = registry.load_trained(gb.BACKBONES[backbone], seed, self.profile, self.device, self.smoke)
            self._networks[key] = loaded.network
        return self._networks[key]

    def networks(self) -> list:
        return [self.network(backbone, seed) for backbone in gb.BACKBONES for seed in self.seeds]

    @property
    def labels(self) -> list[str]:
        return gb.branch_labels(self.seeds)

    @property
    def judge(self):
        if self._judge is None:
            self._judge = load_judge(self.profile.classifier, CHECKPOINT_DIR / "judge.pt", self.device)
        return self._judge

    @property
    def real_test(self) -> Split:
        if self._test is None:
            self._test = load_split("test", device=self.device)
        return self._test


def run_unit(unit: Unit, ctx: Context) -> dict:
    """算出一個單位的紀錄（不寫檔）。"""
    profile, device = ctx.profile, ctx.device
    batch = profile.evaluation.generation_batch
    start = utc_timestamp()
    if unit.kind == "real":
        per_class = gb.REAL_IMAGES_PER_CLASS if not ctx.smoke else profile.evaluation.images_per_class
        steps_of = ctx.schedule.num_timesteps
        timesteps = tuple(t for t in gb.BRANCH_TIMESTEPS if t < steps_of) or (steps_of // 2,)
        record = real_record(ctx.networks(), ctx.labels, first_per_class(ctx.real_test, per_class), ctx.schedule,
                             timesteps, batch, device)
    elif unit.kind == "trajectory":
        per_class = gb.TRAJECTORY_IMAGES_PER_CLASS if not ctx.smoke else profile.evaluation.images_per_class
        record = trajectory_record(
            ctx.network(unit.backbone, unit.seed), ctx.networks(), ctx.labels, ctx.schedule, profile.data.image_shape,
            per_class, ctx.steps, unit.w, f"phase17|branches|trajectory|{gb.BACKBONES[unit.backbone]}|s{unit.seed}",
            batch, device,
        )
        record.update(model=gb.BACKBONES[unit.backbone], train_seed=unit.seed)
    else:
        swap = unit.swap
        root = sets_root(ctx.smoke)
        pt_path, json_path = generated_paths(swap.set_id, root=root)
        if pt_path.exists() and json_path.exists() and not generated_is_stale(swap.set_id, root=root):
            print(f"  沿用既有的集合 {pt_path}")
            generation = read_json(json_path)["generation"]
        else:
            images, labels, generation = generate_set(
                swap_sampler(ctx.network(swap.cond, swap.cond_seed), ctx.network(swap.uncond, swap.uncond_seed),
                             ctx.schedule, ctx.steps),
                sample_shape=profile.data.image_shape, n_per_class=profile.evaluation.images_per_class,
                batch_size=batch, gen_seed=swap.gen_seed, w=swap.w, device=device,
            )
            save_generated(
                swap.set_id, images, labels,
                metadata=metadata_block(start_timestamp=start, config=profile,
                                        seeds={"train": None, "gen": swap.gen_seed, "tstr": swap.tstr_seed, "fit": None}),
                generation=generation, root=root,
            )
        generated = load_generated(swap.set_id, root=root)
        record = {
            "set_id": swap.set_id, "kind": swap.kind,
            "cond": {"backbone": swap.cond, "model": swap.cond_model, "train_seed": swap.cond_seed,
                     "checkpoint": str(registry.checkpoint_path(swap.cond_model, swap.cond_seed, ctx.smoke))},
            "uncond": {"backbone": swap.uncond, "model": swap.uncond_model, "train_seed": swap.uncond_seed,
                       "checkpoint": str(registry.checkpoint_path(swap.uncond_model, swap.uncond_seed, ctx.smoke))},
            "sampler": gb.SWAP_SAMPLER, "steps": ctx.steps, "w": swap.w, "reference_cell": swap.reference_cell,
            "valid": generation["nonfinite_count"] == 0, "generation": generation,
            **score_set(generated, ctx.judge, ctx.real_test, profile, swap.tstr_seed, device),
            "generated_file": str(pt_path),
        }
    record["metadata"] = metadata_block(
        start_timestamp=start, config=profile,
        seeds={"train": None, "gen": unit.swap.gen_seed if unit.swap else None,
               "tstr": unit.swap.tstr_seed if unit.swap else None, "fit": None},
    )
    return record


def pending(units: list[Unit], validity: dict[float, bool | None]) -> list[Unit]:
    return [unit for unit in units if status(unit, validity) == "missing"]


def do_list(units: list[Unit], validity: dict[float, bool | None]) -> int:
    text = {"done": "已完成", "missing": "未執行", "waiting": "等對照", "withheld": "不跑（對照沒有通過）"}
    for unit in units:
        print(f"{unit.name}\t{unit.kind}\t{text[status(unit, validity)]}")
    for w, valid in validity.items():
        print(f"w = {w:g} 的有效性：{ {True: '通過', False: '不通過', None: '對照還沒齊'}[valid] }")
    return 0


def do_missing(units: list[Unit], validity: dict[float, bool | None]) -> int:
    """該跑而沒跑的單位。等對照的跨骨幹集合也列出來；依規則不跑的不算缺。"""
    for unit in units:
        state = status(unit, validity)
        if state in ("missing", "waiting"):
            print(f"{unit.name}\t{'未執行' if state == 'missing' else '等對照'}")
    return 0


def do_dry_run(units: list[Unit], validity: dict[float, bool | None], ctx: Context) -> int:
    """成本閘門要的估時：每一種骨幹配對量一批，再外推到整組；等對照的跨骨幹集合也算進去（上限）。"""
    todo = [unit for unit in units if status(unit, validity) in ("missing", "waiting")]
    print(f"=== 現況 ===\n單位 {len(units)} 個，待執行 {len(todo)} 個（含等對照的跨骨幹集合）")
    profile = ctx.profile
    batch = profile.evaluation.generation_batch
    total_images = profile.evaluation.images_per_class * 10
    total = 0.0
    rates: dict[tuple[str, str], float] = {}
    for unit in todo:
        if unit.swap is None:
            continue
        key = (unit.swap.cond, unit.swap.uncond)
        if key not in rates:
            sampler = swap_sampler(ctx.network(unit.swap.cond, unit.swap.cond_seed),
                                   ctx.network(unit.swap.uncond, unit.swap.uncond_seed), ctx.schedule, ctx.steps)
            labels = balanced_labels(batch // 10, ctx.device)
            generator = torch.Generator(device=ctx.device).manual_seed(unit.swap.gen_seed)
            if ctx.device.type == "cuda":
                torch.cuda.synchronize()
            begin = time.perf_counter()
            sampler(shape=(labels.shape[0], *profile.data.image_shape), labels=labels, w=unit.swap.w,
                    generator=generator, device=ctx.device)
            if ctx.device.type == "cuda":
                torch.cuda.synchronize()
            rates[key] = (time.perf_counter() - begin) / labels.shape[0]
        total += rates[key] * total_images + EVALUATION_SECONDS
    for (cond, uncond), rate in rates.items():
        count = sum(1 for unit in todo if unit.swap and (unit.swap.cond, unit.swap.uncond) == (cond, uncond))
        print(f"條件 {cond:<5s} 無條件 {uncond:<5s} {rate * total_images:7.0f} 秒／組　待執行 {count:2d} 組")
    records = sum(1 for unit in todo if unit.swap is None)
    print(f"分支紀錄 {records} 個：每個不到一分鐘，合計以 {records} 分鐘計")
    total += 60.0 * records
    print(f"\n總計約 **{total / 3600:.2f} GPU-小時**（跨骨幹的集合只在對照通過的 w 上跑，這是上限）")
    return 0


def do_run(units: list[Unit], ctx: Context) -> int:
    failures = 0
    for index, unit in enumerate(units):
        # 每個單位開跑前重看一次有效性：對照剛跑完，跨骨幹的集合才知道自己能不能跑。冒煙模式不寫紀錄，無從判斷，一律跑。
        validity = {w: True for w in gb.SWAP_WS} if ctx.smoke else current_validity(ctx.seeds)
        state = "missing" if ctx.smoke else status(unit, validity)
        if state != "missing":
            if state in ("waiting", "withheld"):
                print(f"[{index + 1}/{len(units)}] {unit.name}：{'對照還沒齊' if state == 'waiting' else '對照沒有通過有效性規則'}，不跑")
            continue
        print(f"[{index + 1}/{len(units)}] {unit.name}")
        begin = time.perf_counter()
        try:
            record = run_unit(unit, ctx)
        except Exception as error:  # noqa: BLE001  一個單位失敗不該讓整批停下來；最後以非零結束
            failures += 1
            print(f"  失敗：{type(error).__name__}: {error}")
            continue
        seconds = time.perf_counter() - begin
        if unit.swap is not None:
            print(f"  TSTR {record['tstr']['accuracy']:.4f}　FD {record['features']['fd']:.2f}　"
                  f"coverage {record['features']['prdc']['coverage']:.4f}　valid {record['valid']}　{seconds:.0f} 秒")
        else:
            print(f"  {record['n_images']} 張 × {len(record['timesteps'])} 個時間步　{seconds:.0f} 秒")
        if ctx.smoke:
            print("  smoke 模式：不寫入紀錄")
            continue
        write_json(unit.record, record)
        print(f"  已寫入 {unit.record}")
    if not ctx.smoke:
        for w, valid in current_validity(ctx.seeds).items():
            print(f"w = {w:g} 的有效性：{ {True: '通過', False: '不通過', None: '對照還沒齊'}[valid] }")
    return 1 if failures else 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="DiT 的引導分支診斷（Phase 17）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="每個單位的狀態")
    mode.add_argument("--dry-run", action="store_true", help="估時：每一種骨幹配對量一批再外推")
    mode.add_argument("--run", action="store_true", help="執行還沒有紀錄的單位（跨骨幹的集合只在對照通過的 w 上）")
    mode.add_argument("--missing", action="store_true", help="列出該跑而沒跑的單位")
    parser.add_argument("--filter", default=None, help="只處理名字符合這個 glob 的單位")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    marker = run_marker()
    if not args.smoke and (marker.dataset, marker.study) != ("cifar10", "primary"):
        raise SystemExit("dit_guidance.py 只在 runs/cifar10_primary/ 執行（plan.md §3.4）；冒煙測試加 --smoke")

    seeds = (TRAIN_SEEDS[0],) if args.smoke else TRAIN_SEEDS
    units = select(all_units(seeds), args.filter)
    validity = {w: None for w in gb.SWAP_WS} if args.smoke else current_validity(seeds)
    if args.list:
        return do_list(units, validity)
    if args.missing:
        return do_missing(units, validity)

    ctx = Context(args.smoke)
    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {ctx.profile.name}")
    print(f"device  : {ctx.device}")
    print(f"records : {DIT_GUIDANCE_DIR}　sets : {sets_root(args.smoke)}")
    if args.dry_run:
        return do_dry_run(units, validity, ctx)
    return do_run(units, ctx)


if __name__ == "__main__":
    raise SystemExit(main())
