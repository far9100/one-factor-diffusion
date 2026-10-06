# DiT 的引導診斷（plan.md §4.7 第 9 項 (c) 與第 10 項 (c)、§3.4）：Phase 17 的分支紀錄與分支交換，Phase 18 的引導向量。
"""矩陣外的量測：不訓練任何網路，用主資料集目錄已有的 `ddpm_unet_pixel` 與 `ddpm_dit_pixel` 權重（各三個種子）。

Phase 17 的三種單位，依這個順序執行：

1. 分支的內積紀錄（`results/phase17/dit_guidance/branches/`）：`real.json` 是真實測試影像加噪後的點，
   `trajectory_{model}_s{seed}_w{w}.json` 是每個網路自己的 DDIM-50 取樣軌跡上的點。
2. 對照集合：條件分支與無條件分支來自同骨幹、不同種子的兩個網路。
3. 跨骨幹的交換集合。**只在對照通過有效性規則的 w 上跑**：對照若已經離開純模型太遠，交換就不能判讀。

Phase 18 的單位接在後面（紀錄在 `results/phase18/guidance_vector/`，集合在 `generated/phase18/`），全部在 `w_main`：

4. 既有集合的補記（`distances/stored.json`）：兩個骨幹在 w 網格上的純格位與 Phase 17 的交換集合，兩兩之間的 FD 與像素統計。
   移植與時間窗的前提（兩個純模型被推動的距離分得開）由這份紀錄決定，所以排在最前面。
5. 類別掃描（`sweeps/`）：在真實影像加噪後的點與每個網路自己軌跡上的點，每個網路算十個類別的條件預測與一個無條件預測。
6. 移植：條件預測來自一個網路、引導向量整個來自另一個。先是同骨幹的對照，**通過有效性規則才跑**跨骨幹的。
7. 時間窗：網路自己取樣，只在前半或後半開引導；最後是時間窗的集合兩兩之間的距離（`distances/windows.json`）。

集合的評分用的是與格位相同的函式（TSTR、TRTS、FD、PRDC；不含記憶化）。紀錄永不覆寫（§2.4 第 3 條）：有紀錄的單位一律跳過。
`--check` 是 Phase 18 開跑前的檢核：包裝在退化成純模型的三種情形下，一批影像要重現已存的格位。

    uv run python ../../scripts/dit_guidance.py --list | --dry-run | --check | --run | --missing [--filter GLOB] [--smoke]
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile, run_marker
from genlab.data import Split, from_uint8, load_split, to_uint8
from genlab.diffusion.cfg import BranchSwap, GuidanceTransplant
from genlab.diffusion.ddim import ddim_sample, ddim_timesteps
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import guidance_branches as gb
from genlab.eval import guidance_vector as gv
from genlab.eval.classifier_metrics import load_judge, trts, tstr
from genlab.eval.feature_metrics import feature_stats, frechet_distance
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
from genlab.matrix import TRAIN_SEEDS, format_knob_value, gen_seed, make_cell_id
from genlab.nn.classifier import embed
from genlab.training import CHECKPOINT_DIR
from genlab.utils import (
    CELLS_DIR,
    DIT_GUIDANCE_DIR,
    GUIDANCE_VECTOR_DIR,
    derive_seed,
    metadata_block,
    read_json,
    setup_runtime,
    utc_timestamp,
    write_json,
)

BRANCHES_DIR = DIT_GUIDANCE_DIR / "branches"
SWAPS_DIR = DIT_GUIDANCE_DIR / "swaps"
DISTANCES_DIR = GUIDANCE_VECTOR_DIR / "distances"
VECTOR_SETS_DIR = GUIDANCE_VECTOR_DIR / "sets"
SWEEPS_DIR = GUIDANCE_VECTOR_DIR / "sweeps"
# 每組評估的估時（TSTR 的分類器訓練為主）；dry run 用，實際值由已完成的紀錄看。
EVALUATION_SECONDS = 15.0
# Phase 18 的估時：每組多出來的量尺（載入兩到三個已存的集合、抽特徵）、距離紀錄裡每個集合的份（載入、特徵、它那一列的 FD）。
RULER_SECONDS = 5.0
DISTANCE_SECONDS_PER_SET = 3.0
# 補記時重算每個已存集合對真實資料的 FD；與它的紀錄相對差超過這個值就拒絕：磁碟上的集合不是紀錄描述的那一組。
STORED_FD_TOLERANCE = 1e-4
# `--check` 的判準：每個像素與已存的格位至多差一個色階，而且至少這個比例的像素完全相同。
# 包裝在這三種情形下的算式與純模型逐項相同，預期是全部相同；留一個色階是給 GPU 上不保證逐位元重現的捲積。
CHECK_MAX_LEVELS = 1
CHECK_MIN_IDENTICAL = 0.999


class Unit(NamedTuple):
    """一個可以單獨執行、單獨有紀錄的單位。

    `kind`：Phase 17 的 real、trajectory、control、cross；Phase 18 的 distances_stored、sweep_real、sweep_trajectory、
    transplant_control、transplant_cross、window、distances_windows。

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
    guided: gv.GuidedSet | None = None


class Gate(NamedTuple):
    """Phase 18 的單位能不能跑，由已有的紀錄決定（§4.7 第 10 項 (c)）。

    `precondition`：兩個純模型被推動的距離之差超過門檻；None 是既有集合的補記還沒做，量不出來。
    `transplant`：兩組移植對照的有效性；None 是對照還沒齊。`windows`：時間窗的集合是不是都有紀錄了。
    預設值是「全部未定」，只處理 Phase 17 單位的呼叫端不必給。
    """

    precondition: bool | None = None
    transplant: bool | None = None
    windows: bool = False


GATED_KINDS = ("transplant_control", "transplant_cross", "window", "distances_windows")


def sets_root(smoke: bool) -> Path:
    """交換集合放在 `generated/phase17/`：V2 與 `rescore.py` 讀的是 `generated/` 本身，不會撿到它們。"""
    return generated_root(smoke) / "phase17"


def vector_sets_root(smoke: bool) -> Path:
    """移植與時間窗的集合放在 `generated/phase18/`，理由與 `sets_root` 相同。"""
    return generated_root(smoke) / "phase18"


def branch_units(seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[Unit]:
    """Phase 17 的單位：分支的內積紀錄，再來是交換集合（對照在前）。"""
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


def vector_units(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[Unit]:
    """Phase 18 的單位，依執行的順序：補記、類別掃描、移植（對照在前）、時間窗、時間窗集合之間的距離。"""
    units = [Unit("distances-stored", "distances_stored", DISTANCES_DIR / "stored.json", w=w),
             Unit("sweep-real", "sweep_real", SWEEPS_DIR / "real.json", w=w)]
    for backbone, model in gb.BACKBONES.items():
        for seed in seeds:
            name = f"trajectory_{model}_s{seed}_w{format_knob_value(w)}"
            units.append(Unit(f"sweep-{name}", "sweep_trajectory", SWEEPS_DIR / f"{name}.json",
                              backbone=backbone, seed=seed, w=w))
    for item in gv.transplant_sets(w, seeds) + gv.window_sets(w, seeds):
        kind = "window" if item.kind == "window" else f"transplant_{item.kind}"
        units.append(Unit(item.set_id, kind, VECTOR_SETS_DIR / f"{item.set_id}.json", w=w, guided=item))
    units.append(Unit("distances-windows", "distances_windows", DISTANCES_DIR / "windows.json", w=w))
    return units


def all_units(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> list[Unit]:
    return branch_units(seeds) + vector_units(w, seeds)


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


def current_gate(w: float, seeds: tuple[int, ...] = TRAIN_SEEDS) -> Gate:
    """由補記與已有的集合紀錄算 Phase 18 的閘門。對照的 φ 用補記裡兩個純模型的位移當單位。"""
    stored = DISTANCES_DIR / "stored.json"
    if not stored.exists():
        return Gate()
    reference = gv.displacement_reference(gv.pure_displacements(read_json(stored), w, seeds))
    records = load_records(VECTOR_SETS_DIR)
    controls: dict[str, tuple[float | None, float]] = {}
    for item in gv.transplant_sets(w, seeds):
        record = records.get(item.set_id)
        if item.kind != "control" or record is None:
            continue
        block = record["rulers"]
        # 有非有限值的集合量不出位移：當成沒有通過
        score = gv.transplant_score(block["displacement"], reference["d_unet"], reference["d_dit"], item.base) if record["valid"] else None
        controls[item.base] = (score, block["off_axis"])
    windows = all(item.set_id in records for item in gv.window_sets(w, seeds))
    return Gate(reference["holds"], gv.transplant_validity(controls), windows)


def status(unit: Unit, validity: dict[float, bool | None], gate: Gate = Gate()) -> str:
    """done：有紀錄。withheld：依規則不跑。waiting：決定它能不能跑的紀錄還沒有。missing：該跑而沒跑。

    Phase 17：跨骨幹的交換看那個 w 的對照。Phase 18：移植與時間窗先看前提，跨骨幹的移植再看對照；
    時間窗集合之間的距離要等那些集合都有紀錄。
    """
    if unit.record.exists():
        return "done"
    if unit.kind == "cross":
        valid = validity.get(unit.w)
        if valid is False:
            return "withheld"
        if valid is None:
            return "waiting"
    if unit.kind in GATED_KINDS:
        if gate.precondition is None:
            return "waiting"
        if gate.precondition is False:
            return "withheld"
        if unit.kind == "transplant_cross" and gate.transplant is not True:
            return "withheld" if gate.transplant is False else "waiting"
        if unit.kind == "distances_windows" and not gate.windows:
            return "waiting"
    return "missing"


def select(units: list[Unit], pattern: str | None) -> list[Unit]:
    return units if pattern is None else [unit for unit in units if fnmatch.fnmatch(unit.name, pattern)]


# --------------------------------------------------------------------------------------
# 量測（Phase 17）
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
def trajectory_states(network, schedule: NoiseSchedule, shape: tuple[int, ...], per_class: int, steps: int, w: float,
                      seed: int, batch_size: int, device, targets: list[int]):
    """`network` 自己的 DDIM 軌跡上、落在 `targets` 那些時間步的狀態：每一批給出 (標籤, {時間步: 狀態})。

    `on_step(step, x)` 給的是「處理完 `step` 之後」的狀態，也就是序列裡下一個時間步的輸入；所以要留的是
    下一步落在目標上的那些呼叫。這樣不必知道 `guided_prediction` 怎麼把條件與無條件串成一批。
    """
    sequence = list(ddim_timesteps(schedule.num_timesteps, steps))
    following = {sequence[i]: sequence[i + 1] for i in range(len(sequence) - 1)}
    wanted = set(targets)
    generator = torch.Generator(device=device).manual_seed(seed)
    all_labels = balanced_labels(per_class, device)
    for start in range(0, all_labels.shape[0], batch_size):
        y = all_labels[start:start + batch_size]
        # 初始雜訊在這裡抽、再交給取樣器：序列的第一個時間步的狀態就是它，`on_step` 拿不到（T 很小的冒煙設定會用到）。
        x_init = torch.randn((y.shape[0], *shape), generator=generator, device=device, dtype=torch.float32)
        states: dict[int, torch.Tensor] = {sequence[0]: x_init} if sequence[0] in wanted else {}

        def keep(step: int, x: torch.Tensor, states: dict[int, torch.Tensor] = states) -> None:
            if following.get(step) in wanted:
                states[following[step]] = x.clone()

        ddim_sample(network, schedule, (y.shape[0], *shape), y, steps=steps, w=w, generator=generator, device=device,
                    x_init=x_init, on_step=keep)
        yield y, states


@torch.no_grad()
def trajectory_record(network, networks: list, labels: list[str], schedule: NoiseSchedule, shape: tuple[int, ...],
                      per_class: int, steps: int, w: float, seed_key: str, batch_size: int, device) -> dict:
    """`network` 自己的 DDIM 軌跡上的點：取樣途中在幾個時間步留下狀態，再讓每個網路在同一個狀態上算兩個分支。"""
    targets = gb.nearest_timesteps(list(ddim_timesteps(schedule.num_timesteps, steps)))
    accumulators = {t: gb.GramAccumulator(labels) for t in targets}
    seed = derive_seed(seed_key)
    n_images = 0
    for y, states in trajectory_states(network, schedule, shape, per_class, steps, w, seed, batch_size, device, targets):
        n_images += int(y.shape[0])
        for t_value, x_t in states.items():
            t = torch.full((y.shape[0],), t_value, device=device, dtype=torch.int64)
            accumulators[t_value].add(branch_vectors(networks, x_t, t, y))
    return {"kind": "trajectory", "labels": labels, "timesteps": targets, "n_images": n_images,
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
# 量測（Phase 18）
# --------------------------------------------------------------------------------------


def window_active(sequence: list[int], window: str | None):
    """時間窗的判斷函式，交給 `GuidanceTransplant`：只看時間步在不在窗裡。沒有窗（每一步都引導）是 None。"""
    if window is None:
        return None
    inside = gv.window_timesteps(sequence, window)
    return lambda step: int(step) in inside


def guided_sampler(base, guide, schedule: NoiseSchedule, steps: int, w: float, active=None):  # noqa: ANN001
    """`generate.SamplerFn` 形狀的 DDIM 取樣器，模型是 `GuidanceTransplant`。

    `generate_set` 會把集合的 w 傳給取樣器。包裝回傳的已經是引導後的預測，所以交給 `ddim_sample` 的 w 一律是 1；
    照 `swap_sampler` 的寫法把 w 轉傳下去，就會在引導過的預測上再引導一次。傳進來的 w 只用來核對：
    與包裝的不同，就是呼叫端把另一個集合的 w 配給了這個取樣器。
    """
    model = GuidanceTransplant(base, guide, w, active)

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        if float(w) != model.w:
            raise ValueError(f"取樣器是為 w = {model.w:g} 建的，卻被要求生成 w = {float(w):g} 的集合")
        return ddim_sample(model, schedule, shape, labels, steps=steps, w=1.0, generator=generator, device=device)

    return sampler


@torch.no_grad()
def set_stats(judge, split: Split, ridge: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """一個集合在 judge 特徵空間裡的 (μ, Σ)：與 `feature_metrics` 同一個嵌入、同一個 ridge。搬到 CPU，之後只做 256 維的分解。"""
    mu, sigma = feature_stats(embed(judge, split.images.to(device)), ridge=ridge)
    return mu.cpu(), sigma.cpu()


def distance_matrix(stats: list[tuple[torch.Tensor, torch.Tensor]]) -> list[list[float]]:
    """集合兩兩之間的 FD。每一對只算一次（清單裡排在前面的當參考分布），對稱地填進矩陣；對角線是 0。"""
    count = len(stats)
    matrix = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            matrix[i][j] = matrix[j][i] = frechet_distance(*stats[i], *stats[j])
    return matrix


def measure_sets(sources, judge, real_stats, ridge: float, device) -> dict:  # noqa: ANN001
    """幾個集合兩兩之間的 FD、各自對真實測試集的 FD、各自的像素統計。

    `sources` 是 (名字, 載入函式) 的清單：一次只載入一個集合，量完就放掉（一組一萬張影像約 120 MB）。
    """
    names: list[str] = []
    stats: list[tuple[torch.Tensor, torch.Tensor]] = []
    fd_real: dict[str, float] = {}
    pixel: dict[str, dict] = {}
    for name, load in sources:
        split = load()
        names.append(name)
        stats.append(set_stats(judge, split, ridge, device))
        fd_real[name] = frechet_distance(*real_stats, *stats[-1])
        pixel[name] = gv.pixel_statistics(split.images)
    return {"sets": names, "fd": distance_matrix(stats), "fd_real": fd_real, "pixel": pixel}


def verify_stored(fd_real: dict[str, float], recorded: dict[str, float]) -> None:
    """已存的集合要重現它的紀錄裡對真實資料的 FD；不然磁碟上的集合不是紀錄描述的那一組（例如被別的執行換掉了）。"""
    off = {name: (fd_real[name], value) for name, value in recorded.items()
           if abs(fd_real[name] - value) > STORED_FD_TOLERANCE * abs(value)}
    if off:
        lines = "；".join(f"{name}：重算 {now:.6f}、紀錄 {then:.6f}" for name, (now, then) in off.items())
        raise RuntimeError(f"已存的集合與它的紀錄對不上（對真實資料的 FD）：{lines}")


def set_rulers(stats, origin, reference, guide=None) -> dict:  # noqa: ANN001
    """一組的量尺：到引導軸起點（條件網路 w = 1 的格位）與終點（它在同一個 w 的格位）的 FD，與軸本身的長度。

    `guide` 是引導向量來源那個網路自己的格位（移植才有）：多記一個到它的 FD。
    """
    block = gv.rulers(frechet_distance(*origin, *stats), frechet_distance(*reference, *stats), frechet_distance(*origin, *reference))
    if guide is not None:
        block["fd_guide"] = frechet_distance(*guide, *stats)
    return block


@torch.no_grad()
def class_predictions(network, x: torch.Tensor, t: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """一個網路在同一批狀態上的十個類別條件預測 (K, N, …) 與無條件預測 (N, …)。"""
    n = x.shape[0]
    classes = torch.stack([network(x, t, torch.full((n,), c, device=x.device, dtype=torch.int64)) for c in range(num_classes)])
    null = torch.full((n,), network.null_label_index, device=x.device, dtype=torch.int64)
    return classes, network(x, t, null)


def sweep_add(accumulator: gv.SweepAccumulator, networks: list, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
              num_classes: int) -> None:
    predictions = [class_predictions(network, x_t, t, num_classes) for network in networks]
    accumulator.add(x_t, y, [classes for classes, _ in predictions], [uncond for _, uncond in predictions])


@torch.no_grad()
def sweep_real_record(networks: list, names: list[str], split: Split, schedule: NoiseSchedule, timesteps: tuple[int, ...],
                      batch_size: int, num_classes: int, device) -> dict:
    """真實影像加噪後的點上的類別掃描。每張影像一個固定的雜訊，每個時間步共用。"""
    shape = tuple(split.images.shape[1:])
    accumulators = {t: gv.SweepAccumulator(names, shape) for t in timesteps}
    seed_key = "phase18|sweep|real"
    seed = derive_seed(seed_key)
    generator = torch.Generator(device=device).manual_seed(seed)
    for start in range(0, split.images.shape[0], batch_size):
        x0 = split.images[start:start + batch_size].to(device)
        y = split.labels[start:start + batch_size].to(device)
        noise = torch.randn(x0.shape, generator=generator, device=device, dtype=x0.dtype)
        for t_value in timesteps:
            t = torch.full((x0.shape[0],), t_value, device=device, dtype=torch.int64)
            sweep_add(accumulators[t_value], networks, schedule.q_sample(x0, t, noise), t, y, num_classes)
    return {"kind": "real", "networks": names, "timesteps": list(timesteps), "n_images": int(split.images.shape[0]),
            "bands": list(gv.BAND_NAMES), "seed": seed, "seed_key": seed_key,
            "statistics": {str(t): accumulators[t].record() for t in timesteps}}


@torch.no_grad()
def sweep_trajectory_record(network, networks: list, names: list[str], schedule: NoiseSchedule, shape: tuple[int, ...],
                            per_class: int, steps: int, w: float, seed_key: str, batch_size: int, num_classes: int,
                            device) -> dict:
    """`network` 自己的 DDIM 軌跡上的類別掃描：狀態的取法與 `trajectory_record` 相同。"""
    targets = gb.nearest_timesteps(list(ddim_timesteps(schedule.num_timesteps, steps)), gv.SWEEP_TIMESTEPS)
    accumulators = {t: gv.SweepAccumulator(names, shape) for t in targets}
    seed = derive_seed(seed_key)
    n_images = 0
    for y, states in trajectory_states(network, schedule, shape, per_class, steps, w, seed, batch_size, device, targets):
        n_images += int(y.shape[0])
        for t_value, x_t in states.items():
            t = torch.full((y.shape[0],), t_value, device=device, dtype=torch.int64)
            sweep_add(accumulators[t_value], networks, x_t, t, y, num_classes)
    return {"kind": "trajectory", "networks": names, "timesteps": targets, "n_images": n_images,
            "bands": list(gv.BAND_NAMES), "sampler": gv.SAMPLER, "steps": steps, "w": w, "seed": seed, "seed_key": seed_key,
            "statistics": {str(t): accumulators[t].record() for t in targets}}


def first_batch(sampler, profile, seed: int, w: float, device) -> torch.Tensor:  # noqa: ANN001
    """`generate_set` 的第一批（同一個種子、同一個批次大小、依類別排序的標籤），量化成 uint8。"""
    labels = balanced_labels(profile.evaluation.images_per_class, device)[:profile.evaluation.generation_batch]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    samples = sampler(shape=(labels.shape[0], *profile.data.image_shape), labels=labels, w=w, generator=generator, device=device)
    return to_uint8(samples).cpu()


def batch_agreement(images: torch.Tensor, reference: torch.Tensor) -> tuple[float, int]:
    """兩批 uint8 影像逐像素完全相同的比例，與最大的差（色階）。"""
    difference = (images.to(torch.int16) - reference.to(torch.int16)).abs()
    return float((difference == 0).double().mean()), int(difference.max())


# --------------------------------------------------------------------------------------
# 執行
# --------------------------------------------------------------------------------------


class Context:
    """一次執行共用的東西：profile、裝置、六個網路、排程；judge、測試集與集合的特徵統計用到才載入。"""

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
        self._real_stats = None
        self._pure_stats: dict[tuple[str, int, float], tuple] = {}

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
    def names(self) -> list[str]:
        return gv.network_labels(self.seeds)

    @property
    def w_main(self) -> float:
        return float(self.profile.evaluation.w_main)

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

    def stats(self, split: Split) -> tuple[torch.Tensor, torch.Tensor]:
        return set_stats(self.judge, split, self.profile.evaluation.fd_ridge, self.device)

    @property
    def real_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._real_stats is None:
            self._real_stats = self.stats(self.real_test)
        return self._real_stats

    def pure_set(self, backbone: str, seed: int, w: float) -> Split:
        """一個純格位的生成集合。

        正式執行讀已存的（`generated/{cell_id}.pt`，矩陣階段產生的那一份）：量尺要量的是格位 JSON 描述的那一組。
        冒煙模式沒有格位，當場用同一個取樣器與同一個 `gen_seed` 生成。
        """
        model = gb.BACKBONES[backbone]
        if not self.smoke:
            cell_id = make_cell_id(model, gv.SAMPLER, gv.STEPS, w, seed)
            path = generated_paths(cell_id)[0]
            if not path.exists():
                raise FileNotFoundError(f"缺少 {path}：引導向量的量尺要用已存的純格位，請先跑矩陣階段（run_matrix.py --run）")
            return load_generated(cell_id)
        network = self.network(backbone, seed)

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_sample(network, self.schedule, shape, labels, steps=self.steps, w=w, generator=generator, device=device)

        images, labels, _ = generate_set(
            sampler, sample_shape=self.profile.data.image_shape, n_per_class=self.profile.evaluation.images_per_class,
            batch_size=self.profile.evaluation.generation_batch, gen_seed=gen_seed(model, seed), w=w, device=self.device,
        )
        return Split(images=from_uint8(images), labels=labels)

    def pure_stats(self, backbone: str, seed: int, w: float) -> tuple[torch.Tensor, torch.Tensor]:
        key = (backbone, seed, float(w))
        if key not in self._pure_stats:
            self._pure_stats[key] = self.stats(self.pure_set(backbone, seed, w))
        return self._pure_stats[key]


def network_block(backbone: str, seed: int, smoke: bool) -> dict:
    model = gb.BACKBONES[backbone]
    return {"backbone": backbone, "model": model, "train_seed": seed,
            "checkpoint": str(registry.checkpoint_path(model, seed, smoke))}


def recorded_fd(path: Path) -> float:
    """一個格位或交換集合的紀錄裡對真實資料的 FD：補記拿它核對磁碟上的集合是不是紀錄描述的那一組。"""
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}：補記要拿這份紀錄核對已存的集合，請先跑矩陣階段（run_matrix.py --run）")
    return float(read_json(path)["features"]["fd"])


def stored_distances(ctx: Context) -> dict:
    """既有集合的補記（§4.7 第 10 項 (c)(i)）：每個網路在 w 網格上的純格位，與已有紀錄的交換集合。"""
    profile = ctx.profile
    sources = [(make_cell_id(model, gv.SAMPLER, gv.STEPS, w, seed), functools.partial(ctx.pure_set, backbone, seed, w))
               for backbone, model in gb.BACKBONES.items() for seed in ctx.seeds for w in profile.evaluation.w_grid]
    recorded: dict[str, float] = {}
    if not ctx.smoke:
        # 冒煙模式不寫紀錄，也就沒有交換集合可以對；只量當場生成的純格位。
        recorded = {name: recorded_fd(CELLS_DIR / f"{name}.json") for name, _ in sources}
        root = sets_root(ctx.smoke)
        for swap in gb.swap_sets(ctx.seeds):
            path = SWAPS_DIR / f"{swap.set_id}.json"
            if path.exists():
                sources.append((swap.set_id, functools.partial(load_generated, swap.set_id, root=root)))
                recorded[swap.set_id] = recorded_fd(path)
    measured = measure_sets(sources, ctx.judge, ctx.real_stats, profile.evaluation.fd_ridge, ctx.device)
    verify_stored(measured["fd_real"], recorded)
    return {"kind": "distances", "name": "stored", "sampler": gv.SAMPLER, "steps": ctx.steps, **measured}


def window_distances(ctx: Context) -> dict:
    """時間窗的集合兩兩之間的 FD：同一個窗下兩個骨幹之間的距離，與同一個網路兩個窗之間的距離。"""
    root = vector_sets_root(ctx.smoke)
    sources = [(item.set_id, functools.partial(load_generated, item.set_id, root=root))
               for item in gv.window_sets(ctx.w_main, ctx.seeds)]
    measured = measure_sets(sources, ctx.judge, ctx.real_stats, ctx.profile.evaluation.fd_ridge, ctx.device)
    return {"kind": "distances", "name": "windows", "sampler": gv.SAMPLER, "steps": ctx.steps, "w": ctx.w_main, **measured}


def guided_record(item: gv.GuidedSet, ctx: Context, start: str) -> dict:
    """生成（或沿用）一組移植或時間窗的集合，評分，並量它在引導軸上的位置。"""
    profile, device = ctx.profile, ctx.device
    root = vector_sets_root(ctx.smoke)
    pt_path, json_path = generated_paths(item.set_id, root=root)
    sequence = list(ddim_timesteps(ctx.schedule.num_timesteps, ctx.steps))
    if pt_path.exists() and json_path.exists() and not generated_is_stale(item.set_id, root=root):
        print(f"  沿用既有的集合 {pt_path}")
        generation = read_json(json_path)["generation"]
    else:
        sampler = guided_sampler(ctx.network(item.base, item.base_seed), ctx.network(item.guide, item.guide_seed),
                                 ctx.schedule, ctx.steps, item.w, window_active(sequence, item.window))
        images, labels, generation = generate_set(
            sampler, sample_shape=profile.data.image_shape, n_per_class=profile.evaluation.images_per_class,
            batch_size=profile.evaluation.generation_batch, gen_seed=item.gen_seed, w=item.w, device=device,
        )
        save_generated(
            item.set_id, images, labels,
            metadata=metadata_block(start_timestamp=start, config=profile,
                                    seeds={"train": None, "gen": item.gen_seed, "tstr": item.tstr_seed, "fit": None}),
            generation=generation, root=root,
        )
    generated = load_generated(item.set_id, root=root)
    guide_cell = None if item.kind == "window" else ctx.pure_stats(item.guide, item.guide_seed, item.w)
    rulers = set_rulers(ctx.stats(generated), ctx.pure_stats(item.base, item.base_seed, 1.0),
                        ctx.pure_stats(item.base, item.base_seed, item.w), guide_cell)
    record = {
        "set_id": item.set_id, "kind": item.kind,
        "base": network_block(item.base, item.base_seed, ctx.smoke),
        "guide": network_block(item.guide, item.guide_seed, ctx.smoke),
        "sampler": gv.SAMPLER, "steps": ctx.steps, "w": item.w,
    }
    if item.window is not None:
        record.update(window=item.window, guided_timesteps=sorted(gv.window_timesteps(sequence, item.window), reverse=True))
    record.update(
        reference_cell=item.reference_cell, origin_cell=item.origin_cell,
        valid=generation["nonfinite_count"] == 0, generation=generation,
        **score_set(generated, ctx.judge, ctx.real_test, profile, item.tstr_seed, device),
        rulers=rulers, pixel=gv.pixel_statistics(generated.images), generated_file=str(pt_path),
    )
    return record


def sweep_timesteps(ctx: Context) -> tuple[int, ...]:
    total = ctx.schedule.num_timesteps
    return tuple(t for t in gv.SWEEP_TIMESTEPS if t < total) or (total // 2,)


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
    elif unit.kind == "distances_stored":
        record = stored_distances(ctx)
    elif unit.kind == "distances_windows":
        record = window_distances(ctx)
    elif unit.kind == "sweep_real":
        per_class = gv.SWEEP_REAL_PER_CLASS if not ctx.smoke else profile.evaluation.images_per_class
        record = sweep_real_record(ctx.networks(), ctx.names, first_per_class(ctx.real_test, per_class), ctx.schedule,
                                   sweep_timesteps(ctx), batch, profile.unet.num_classes, device)
    elif unit.kind == "sweep_trajectory":
        per_class = gv.SWEEP_TRAJECTORY_PER_CLASS if not ctx.smoke else profile.evaluation.images_per_class
        # 種子的鍵與 Phase 17 的軌跡紀錄相同：同一個網路、同一個 w 的兩份紀錄描述的是同一批狀態，引導向量的能量可以互相核對。
        record = sweep_trajectory_record(
            ctx.network(unit.backbone, unit.seed), ctx.networks(), ctx.names, ctx.schedule, profile.data.image_shape,
            per_class, ctx.steps, unit.w, f"phase17|branches|trajectory|{gb.BACKBONES[unit.backbone]}|s{unit.seed}",
            batch, profile.unet.num_classes, device,
        )
        record.update(model=gb.BACKBONES[unit.backbone], train_seed=unit.seed)
    elif unit.guided is not None:
        record = guided_record(unit.guided, ctx, start)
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
    item = unit.swap or unit.guided
    record["metadata"] = metadata_block(
        start_timestamp=start, config=profile,
        seeds={"train": None, "gen": item.gen_seed if item else None,
               "tstr": item.tstr_seed if item else None, "fit": None},
    )
    return record


def pending(units: list[Unit], validity: dict[float, bool | None], gate: Gate = Gate()) -> list[Unit]:
    return [unit for unit in units if status(unit, validity, gate) == "missing"]


def explain(unit: Unit, state: str) -> str:
    """一個狀態的說法。等與不跑的理由，Phase 17 的單位是對照，Phase 18 的是前提、對照或前面的集合。"""
    if state == "done":
        return "已完成"
    if state == "missing":
        return "未執行"
    if unit.kind == "cross":
        return "等對照" if state == "waiting" else "不跑（對照沒有通過）"
    if state == "waiting":
        return "等時間窗的集合" if unit.kind == "distances_windows" else "等補記或對照"
    return "不跑（前提或對照沒有通過）"


def print_gates(validity: dict[float, bool | None], gate: Gate) -> None:
    text = {True: "通過", False: "不通過", None: "對照還沒齊"}
    for w, valid in validity.items():
        print(f"w = {w:g} 的有效性：{text[valid]}")
    print(f"Phase 18 的前提（兩個純模型被推動的距離分得開）：{ {True: '成立', False: '不成立', None: '既有集合的補記還沒做'}[gate.precondition] }")
    print(f"移植對照的有效性：{text[gate.transplant]}")


def do_list(units: list[Unit], validity: dict[float, bool | None], gate: Gate) -> int:
    for unit in units:
        print(f"{unit.name}\t{unit.kind}\t{explain(unit, status(unit, validity, gate))}")
    print_gates(validity, gate)
    return 0


def do_missing(units: list[Unit], validity: dict[float, bool | None], gate: Gate) -> int:
    """該跑而沒跑的單位。還在等的也列出來；依規則不跑的不算缺。"""
    for unit in units:
        state = status(unit, validity, gate)
        if state in ("missing", "waiting"):
            print(f"{unit.name}\t{explain(unit, state)}")
    return 0


def time_batch(sampler, profile, seed: int, w: float, device) -> float:  # noqa: ANN001
    """量一批的生成時間，回傳每張影像的秒數。"""
    batch = profile.evaluation.generation_batch
    labels = balanced_labels(batch // 10, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
    begin = time.perf_counter()
    sampler(shape=(labels.shape[0], *profile.data.image_shape), labels=labels, w=w, generator=generator, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - begin) / labels.shape[0]


def do_dry_run(units: list[Unit], validity: dict[float, bool | None], gate: Gate, ctx: Context) -> int:
    """成本閘門要的估時：每一種配對量一批，再外推到整組；還在等的單位也算進去（上限）。"""
    todo = [unit for unit in units if status(unit, validity, gate) in ("missing", "waiting")]
    print(f"=== 現況 ===\n單位 {len(units)} 個，待執行 {len(todo)} 個（含還在等對照或補記的）")
    profile = ctx.profile
    batch = profile.evaluation.generation_batch
    total_images = profile.evaluation.images_per_class * 10
    total = 0.0
    rates: dict[tuple, float] = {}
    counts: dict[tuple, int] = {}
    for unit in todo:
        if unit.swap is not None:
            key = ("交換", unit.swap.cond, unit.swap.uncond, "")
            if key not in rates:
                sampler = swap_sampler(ctx.network(unit.swap.cond, unit.swap.cond_seed),
                                       ctx.network(unit.swap.uncond, unit.swap.uncond_seed), ctx.schedule, ctx.steps)
                rates[key] = time_batch(sampler, profile, unit.swap.gen_seed, unit.swap.w, ctx.device)
            extra = EVALUATION_SECONDS
        elif unit.guided is not None:
            item = unit.guided
            key = ("時間窗" if item.window else "移植", item.base, item.guide, item.window or "")
            if key not in rates:
                sequence = list(ddim_timesteps(ctx.schedule.num_timesteps, ctx.steps))
                sampler = guided_sampler(ctx.network(item.base, item.base_seed), ctx.network(item.guide, item.guide_seed),
                                         ctx.schedule, ctx.steps, item.w, window_active(sequence, item.window))
                rates[key] = time_batch(sampler, profile, item.gen_seed, item.w, ctx.device)
            extra = EVALUATION_SECONDS + RULER_SECONDS
        else:
            continue
        counts[key] = counts.get(key, 0) + 1
        total += rates[key] * total_images + extra
    for key, rate in rates.items():
        label, first, second, window = key
        print(f"{label} {first:<5s} {second:<5s} {window:<5s} {rate * total_images:7.0f} 秒／組　待執行 {counts[key]:2d} 組")

    records = sum(1 for unit in todo if unit.kind in ("real", "trajectory"))
    print(f"分支紀錄 {records} 個：每個不到一分鐘，合計以 {records} 分鐘計")
    total += 60.0 * records

    sweeps = [unit for unit in todo if unit.kind in ("sweep_real", "sweep_trajectory")]
    if sweeps:
        # 類別掃描的成本幾乎全在前向：量一批、一個時間步上全部網路的十一次前向，再依影像數與時間步數外推。
        shape = profile.data.image_shape
        x = torch.randn((batch, *shape), device=ctx.device)
        t = torch.full((batch,), ctx.schedule.num_timesteps // 2, device=ctx.device, dtype=torch.int64)
        y = balanced_labels(batch // 10, ctx.device)
        # 網路先載入、先暖機一次再計時：第一次前向含讀 checkpoint 與 cuDNN 的挑選，算進去會把每一批的時間高估三成。
        networks = ctx.networks()
        sweep_add(gv.SweepAccumulator(ctx.names, shape), networks, x, t, y, profile.unet.num_classes)
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.perf_counter()
        sweep_add(gv.SweepAccumulator(ctx.names, shape), networks, x, t, y, profile.unet.num_classes)
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        per_batch = time.perf_counter() - begin
        timesteps = len(sweep_timesteps(ctx))
        seconds = 0.0
        for unit in sweeps:
            images = 10 * (gv.SWEEP_REAL_PER_CLASS if unit.kind == "sweep_real" else gv.SWEEP_TRAJECTORY_PER_CLASS)
            seconds += math.ceil(images / batch) * timesteps * per_batch
        print(f"類別掃描 {len(sweeps)} 個：一批一個時間步 {per_batch:.1f} 秒，合計 {seconds:.0f} 秒（軌跡的取樣另計，每個不到半分鐘）")
        total += seconds + 30.0 * sum(1 for unit in sweeps if unit.kind == "sweep_trajectory")

    distances = {"distances_stored": len(gb.BACKBONES) * len(ctx.seeds) * len(profile.evaluation.w_grid) + len(gb.swap_sets(ctx.seeds)),
                 "distances_windows": len(gv.window_sets(ctx.w_main, ctx.seeds))}
    for unit in todo:
        if unit.kind in distances:
            seconds = DISTANCE_SECONDS_PER_SET * distances[unit.kind]
            print(f"{unit.name}：{distances[unit.kind]} 個集合，以 {seconds:.0f} 秒計")
            total += seconds
    print(f"\n總計約 **{total / 3600:.2f} GPU-小時**（跨骨幹的集合只在對照通過時跑，這是上限）")
    return 0


def do_check(ctx: Context) -> int:
    """Phase 18 開跑前的檢核（plan.md §5 Phase 18 任務 6）：包裝退化成純模型的三種情形，各一批，要重現已存的格位。

    同一個網路的移植與整段都開的時間窗，算式與那個網路自己的引導預測相同，要重現它在 `w_main` 的格位；
    整段都關的時間窗只剩條件預測，要重現它在 w = 1 的格位——那正是量「被推動的距離」的起點。
    """
    profile, w = ctx.profile, ctx.w_main
    sequence = list(ddim_timesteps(ctx.schedule.num_timesteps, ctx.steps))
    everything, nothing = frozenset(sequence), frozenset()
    cases = [("同一個網路的移植", None, w),
             ("整段都開的時間窗", lambda step: int(step) in everything, w),
             ("整段都關的時間窗", lambda step: int(step) in nothing, 1.0)]
    failures = 0
    for backbone, model in gb.BACKBONES.items():
        seed = ctx.seeds[0]
        network = ctx.network(backbone, seed)
        for label, active, target_w in cases:
            images = first_batch(guided_sampler(network, network, ctx.schedule, ctx.steps, w, active), profile,
                                 gen_seed(model, seed), w, ctx.device)
            reference = to_uint8(ctx.pure_set(backbone, seed, target_w).images[:images.shape[0]])
            identical, worst = batch_agreement(images, reference)
            passed = worst <= CHECK_MAX_LEVELS and identical >= CHECK_MIN_IDENTICAL
            failures += 0 if passed else 1
            cell = make_cell_id(model, gv.SAMPLER, gv.STEPS, target_w, seed)
            print(f"{'通過' if passed else '不通過'}　{model} s{seed}　{label} 對 {cell}："
                  f"{images.shape[0]} 張，完全相同的像素 {identical:.6f}，最大的差 {worst} 個色階")
    return 1 if failures else 0


def do_run(units: list[Unit], ctx: Context) -> int:
    failures = 0
    for index, unit in enumerate(units):
        # 每個單位開跑前重看一次規則：對照或補記剛跑完，後面的單位才知道自己能不能跑。冒煙模式不寫紀錄，無從判斷，一律跑。
        validity = {w: True for w in gb.SWAP_WS} if ctx.smoke else current_validity(ctx.seeds)
        gate = Gate(True, True, True) if ctx.smoke else current_gate(ctx.w_main, ctx.seeds)
        state = "missing" if ctx.smoke else status(unit, validity, gate)
        if state != "missing":
            if state in ("waiting", "withheld"):
                print(f"[{index + 1}/{len(units)}] {unit.name}：{explain(unit, state)}，不跑")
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
        if unit.swap is not None or unit.guided is not None:
            print(f"  TSTR {record['tstr']['accuracy']:.4f}　FD {record['features']['fd']:.2f}　"
                  f"coverage {record['features']['prdc']['coverage']:.4f}　valid {record['valid']}　{seconds:.0f} 秒")
            if unit.guided is not None:
                block = record["rulers"]
                print(f"  被推動的距離 {block['displacement']:.3f}　軸上的位置 {block['position']:.3f}　離軸量 {block['off_axis']:.3f}")
        elif unit.kind in ("distances_stored", "distances_windows"):
            count = len(record["sets"])
            print(f"  {count} 個集合、{count * (count - 1) // 2} 對 FD　{seconds:.0f} 秒")
        else:
            print(f"  {record['n_images']} 張 × {len(record['timesteps'])} 個時間步　{seconds:.0f} 秒")
        if ctx.smoke:
            print("  smoke 模式：不寫入紀錄")
            continue
        write_json(unit.record, record)
        print(f"  已寫入 {unit.record}")
    if not ctx.smoke:
        print_gates(current_validity(ctx.seeds), current_gate(ctx.w_main, ctx.seeds))
    return 1 if failures else 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="DiT 的引導診斷（Phase 17 的分支、Phase 18 的引導向量）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="每個單位的狀態")
    mode.add_argument("--dry-run", action="store_true", help="估時：每一種配對量一批再外推")
    mode.add_argument("--check", action="store_true", help="Phase 18 開跑前的檢核：包裝退化成純模型時重現已存的格位")
    mode.add_argument("--run", action="store_true", help="執行還沒有紀錄的單位（依規則不該跑的不跑）")
    mode.add_argument("--missing", action="store_true", help="列出該跑而沒跑的單位")
    parser.add_argument("--filter", default=None, help="只處理名字符合這個 glob 的單位")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    marker = run_marker()
    if not args.smoke and (marker.dataset, marker.study) != ("cifar10", "primary"):
        raise SystemExit("dit_guidance.py 只在 runs/cifar10_primary/ 執行（plan.md §3.4）；冒煙測試加 --smoke")

    seeds = (TRAIN_SEEDS[0],) if args.smoke else TRAIN_SEEDS
    w_main = float(get_profile(args.smoke).evaluation.w_main)
    units = select(all_units(w_main, seeds), args.filter)
    validity = {w: None for w in gb.SWAP_WS} if args.smoke else current_validity(seeds)
    gate = Gate() if args.smoke else current_gate(w_main, seeds)
    if args.list:
        return do_list(units, validity, gate)
    if args.missing:
        return do_missing(units, validity, gate)

    ctx = Context(args.smoke)
    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {ctx.profile.name}")
    print(f"device  : {ctx.device}")
    print(f"records : {DIT_GUIDANCE_DIR}、{GUIDANCE_VECTOR_DIR}")
    print(f"sets    : {sets_root(args.smoke)}、{vector_sets_root(args.smoke)}")
    if args.check:
        return do_check(ctx)
    if args.dry_run:
        return do_dry_run(units, validity, gate, ctx)
    return do_run(units, ctx)


if __name__ == "__main__":
    raise SystemExit(main())
