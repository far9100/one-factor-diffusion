# 穩健性重打分（plan.md §4.7 第 6 項、§3.4，Phase 9）：已存的生成集合在五個特徵空間裡重算 FD、逐類 PRDC 與 TRTS。
"""只讀、不生成。

`evaluate.py` 在集合過期時會重新生成（`ensure_generated`），而 Phase 8 之後每一份 sidecar 的 commit 都與 HEAD 不同——
經它重算，一格祖先取樣要一到兩小時，最後還會因為 cell JSON 已經存在而失敗。所以這支腳本只經
`generate.load_generated` 讀集合：缺了就回報，絕不補生成。

紀錄寫到 `results/robustness/{space}/{cell_id}.json`，永不覆寫（§2.4 第 3 條）。一個空間裡真實測試集的特徵只算一次。
無條件的格位（C-link 的 prior）在每個空間都用協定 judge 的預測分組，讓特徵空間是唯一的變因。

`--check` 比對協定 judge 的紀錄與 cell JSON（§4.7 第 6 項的容差）；它通過之前，其他空間的數字不該被讀。
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile
from genlab.data import Split, load_split
from genlab.eval import feature_spaces
from genlab.eval.classifier_metrics import trts
from genlab.eval.feature_metrics import feature_stats
from genlab.generate import generated_paths, generated_root, load_generated
from genlab.matrix import Cell, build_ablation_matrix, build_matrix
from genlab.nn.classifier import predict
from genlab.utils import (
    ABLATION_CELLS_DIR,
    CELLS_DIR,
    ROBUSTNESS_DIR,
    metadata_block,
    read_json,
    setup_runtime,
    utc_timestamp,
    write_json,
)


def select(cells: list[Cell], pattern: str | None) -> list[Cell]:
    if pattern is None:
        return cells
    return [c for c in cells if fnmatch.fnmatch(c.cell_id, pattern)]


def cell_json_path(cell_id: str, ablation: bool) -> Path:
    return (ABLATION_CELLS_DIR if ablation else CELLS_DIR) / f"{cell_id}.json"


def record_path(space: str, cell_id: str) -> Path:
    return ROBUSTNESS_DIR / space / f"{cell_id}.json"


def status(cell: Cell, space: str, *, ablation: bool, smoke: bool) -> dict:
    """一個 (格位, 空間) 的現況，只看檔案系統上的事實（與 `run_matrix.status` 同一個原則）。"""
    pt_path, _ = generated_paths(cell.cell_id, generated_root(smoke))
    return {
        "cell": cell,
        "space": space,
        "record": record_path(space, cell.cell_id).exists(),
        "cell_json": cell_json_path(cell.cell_id, ablation).exists(),
        "generated": pt_path.exists(),
    }


def missing_reason(row: dict) -> str | None:
    """沒有紀錄就是缺口。原因分三種，只有「未重打分」是這支腳本補得起來的；另外兩種要先回 evaluate.py。"""
    if row["record"]:
        return None
    if not row["cell_json"]:
        return "格位未評估"
    if not row["generated"]:
        return "缺生成集合"
    return "未重打分"


@torch.no_grad()
def rescore_cell(
    cell_id: str,
    cell: dict,
    generated: Split,
    *,
    space_name: str,
    space: torch.nn.Module,
    real_test: Split,
    real_features: torch.Tensor,
    real_stats: tuple[torch.Tensor, torch.Tensor],
    protocol_judge: torch.nn.Module,
    profile,
    matrix: str,
    checkpoint: Path,
    checkpoint_sha256: str,
    generated_file: Path,
    start: str,
) -> dict:
    """一格在一個空間裡的紀錄（§4.8 的 Phase 9 紀錄）。"""
    cfg = profile.evaluation
    generated = generated.to(real_features.device)
    labels_source = ((cell.get("features") or {}).get("prdc") or {}).get("labels_source", "conditioning")
    # 無條件的格位沒有要求的標籤：evaluate.py 用協定 judge 的預測分組，每個空間都沿用同一組類別。
    labels = predict(protocol_judge, generated.images) if labels_source == "judge" else generated.labels
    features = feature_spaces.feature_block(
        feature_spaces.space_features(space, generated.images), labels, real_features, real_test.labels, real_stats,
        ridge=cfg.fd_ridge, k=cfg.prdc_k, labels_source=labels_source,
    )
    trts_block = None
    if feature_spaces.space_spec(space_name).is_classifier and cell.get("trts") is not None:
        measured = trts(space, generated)
        trts_block = {"accuracy": measured["accuracy"], "per_class": measured["per_class"]}
    return {
        "cell_id": cell_id,
        "space": space_name,
        "matrix": matrix,
        "features": features,
        "trts": trts_block,
        "space_checkpoint_sha256": checkpoint_sha256,
        "metadata": metadata_block(
            start_timestamp=start, config=profile, checkpoint=str(checkpoint), generated_file=str(generated_file),
        ),
    }


def rescore_space(
    space_name: str,
    cells: list[Cell],
    profile,
    device: torch.device,
    *,
    ablation: bool,
    real_test: Split,
    protocol_judge: torch.nn.Module | None,
    smoke: bool,
) -> dict:
    """一個空間的全部缺口：空間載入一次、真實測試集特徵算一次，逐格寫紀錄；已有紀錄的跳過。"""
    space = feature_spaces.load_space(space_name, profile, device)
    if protocol_judge is None:
        protocol_judge = (
            space if space_name == feature_spaces.PROTOCOL_SPACE
            else feature_spaces.load_space(feature_spaces.PROTOCOL_SPACE, profile, device)
        )
    checkpoint = feature_spaces.checkpoint_path(space_name)
    checkpoint_sha256 = feature_spaces.file_sha256(checkpoint)
    cfg = profile.evaluation
    real_features = feature_spaces.space_features(space, real_test.images)
    real_stats = feature_stats(real_features, ridge=cfg.fd_ridge)
    root = generated_root(smoke)
    matrix = "ablation" if ablation else "main"

    counts = {"written": 0, "existing": 0, "skipped": 0}
    started = time.perf_counter()
    for index, cell in enumerate(cells, start=1):
        out = record_path(space_name, cell.cell_id)
        reason = missing_reason(status(cell, space_name, ablation=ablation, smoke=smoke))
        if reason is None:
            counts["existing"] += 1
            continue
        if reason != "未重打分":
            print(f"  跳過 {cell.cell_id}：{reason}")
            counts["skipped"] += 1
            continue
        record = rescore_cell(
            cell.cell_id, read_json(cell_json_path(cell.cell_id, ablation)), load_generated(cell.cell_id, root=root),
            space_name=space_name, space=space, real_test=real_test, real_features=real_features,
            real_stats=real_stats, protocol_judge=protocol_judge, profile=profile, matrix=matrix,
            checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256,
            generated_file=generated_paths(cell.cell_id, root)[0], start=utc_timestamp(),
        )
        if smoke:
            print(f"  smoke 模式：{cell.cell_id} 不寫入")
        else:
            write_json(out, record)
            counts["written"] += 1
        if index % 25 == 0 or index == len(cells):
            print(f"  {space_name}：{index}/{len(cells)}　{time.perf_counter() - started:.0f} 秒", flush=True)
    counts["seconds"] = time.perf_counter() - started
    return counts


def do_list(cells: list[Cell], spaces: list[str], *, ablation: bool, smoke: bool) -> int:
    print(f"{'cell_id':44s} " + " ".join(f"{space:>10s}" for space in spaces))
    pending = 0
    for cell in cells:
        marks = []
        for space in spaces:
            reason = missing_reason(status(cell, space, ablation=ablation, smoke=smoke))
            marks.append("有" if reason is None else "—")
            pending += reason is not None
        print(f"{cell.cell_id:44s} " + " ".join(f"{mark:>10s}" for mark in marks))
    print(f"\n共 {len(cells)} 格 × {len(spaces)} 個空間，缺 {pending} 份紀錄")
    return 0


def do_missing(cells: list[Cell], spaces: list[str], *, ablation: bool, smoke: bool) -> int:
    """列出缺口；完整時什麼都不印（與 `run_matrix.py --missing` 同一個驗收慣例）。"""
    for space in spaces:
        for cell in cells:
            reason = missing_reason(status(cell, space, ablation=ablation, smoke=smoke))
            if reason is not None:
                print(f"{space}\t{cell.cell_id}\t{reason}")
    return 0


def do_check(cells: list[Cell], *, ablation: bool) -> int:
    """協定 judge 的紀錄對 cell JSON（§4.7 第 6 項）：印最大偏差；任何一格超出容差或缺紀錄就非零退出。"""
    worst = {"fd_relative": 0.0, "prdc_absolute": 0.0, "trts_absolute": 0.0}
    failures: list[tuple[str, dict]] = []
    missing = 0
    for cell in cells:
        path = record_path(feature_spaces.PROTOCOL_SPACE, cell.cell_id)
        cell_path = cell_json_path(cell.cell_id, ablation)
        if not (path.exists() and cell_path.exists()):
            missing += 1
            continue
        result = feature_spaces.agreement(read_json(path), read_json(cell_path))
        for key in worst:
            worst[key] = max(worst[key], result[key])
        if not result["passed"]:
            failures.append((cell.cell_id, result))
    print(f"比對 {len(cells) - missing} 格（缺紀錄或缺 cell JSON 的 {missing} 格）")
    print(
        f"最大偏差：FD 相對 {worst['fd_relative']:.2e}（容差 {feature_spaces.AGREEMENT_FD_RELATIVE:.0e}），"
        f"PRDC 絕對 {worst['prdc_absolute']:.2e}，TRTS 絕對 {worst['trts_absolute']:.2e}"
        f"（容差 {feature_spaces.AGREEMENT_ABSOLUTE:.0e}）"
    )
    for cell_id, result in failures:
        print(f"  超出容差：{cell_id}　{result}")
    return 1 if failures or missing else 0


def do_dry_run(cells: list[Cell], spaces: list[str], profile, device: torch.device, *, ablation: bool, smoke: bool) -> int:
    """每個空間載入一次、拿一組已存的集合量一次重打分，再乘上缺口數（§2.4 第 2 條）。"""
    real_test = load_split("test", device=device)
    root = generated_root(smoke)
    cfg = profile.evaluation
    total = 0.0
    for space_name in spaces:
        rows = [status(cell, space_name, ablation=ablation, smoke=smoke) for cell in cells]
        pending = [row for row in rows if missing_reason(row) == "未重打分"]
        blocked = sum(1 for row in rows if missing_reason(row) in ("格位未評估", "缺生成集合"))
        sample = next((row["cell"] for row in rows if row["cell_json"] and row["generated"]), None)
        try:
            space = feature_spaces.load_space(space_name, profile, device)
        except FileNotFoundError as error:
            print(f"{space_name:10s} {error}")
            continue
        if sample is None:
            print(f"{space_name:10s} 沒有任何已存的集合可以量")
            continue
        protocol_judge = (
            space if space_name == feature_spaces.PROTOCOL_SPACE
            else feature_spaces.load_space(feature_spaces.PROTOCOL_SPACE, profile, device)
        )
        begin = time.perf_counter()
        real_features = feature_spaces.space_features(space, real_test.images)
        real_stats = feature_stats(real_features, ridge=cfg.fd_ridge)
        middle = time.perf_counter()
        rescore_cell(
            sample.cell_id, read_json(cell_json_path(sample.cell_id, ablation)), load_generated(sample.cell_id, root=root),
            space_name=space_name, space=space, real_test=real_test, real_features=real_features,
            real_stats=real_stats, protocol_judge=protocol_judge, profile=profile,
            matrix="ablation" if ablation else "main", checkpoint=feature_spaces.checkpoint_path(space_name),
            checkpoint_sha256="dry-run", generated_file=generated_paths(sample.cell_id, root)[0], start=utc_timestamp(),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_cell = time.perf_counter() - middle
        seconds = (middle - begin) + per_cell * len(pending)
        total += seconds
        print(
            f"{space_name:10s} 每格 {per_cell:5.2f} 秒（含第一次的暖機）　待重打分 {len(pending):3d} 格"
            f"　缺格位或集合 {blocked:3d} 格　約 {seconds / 60:.1f} 分"
        )
    print(f"\n合計約 **{total / 3600:.2f} GPU-小時**")
    return 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="在穩健性特徵空間裡重打分已存的生成集合（不生成）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="列出每一格在每個空間的紀錄")
    mode.add_argument("--dry-run", action="store_true", help="每個空間量一格再外推（§2.4 第 2 條）")
    mode.add_argument("--run", action="store_true", help="補齊缺的紀錄，已有的跳過")
    mode.add_argument("--missing", action="store_true", help="列出缺口；完整時什麼都不印")
    mode.add_argument("--check", action="store_true", help="協定 judge 的紀錄對 cell JSON 的一致性（§4.7 第 6 項）")
    parser.add_argument("--space", action="append", choices=list(feature_spaces.ROBUST_SPACES), help="可重複")
    parser.add_argument("--all-spaces", action="store_true", help="五個空間，協定 judge 在最前面")
    parser.add_argument("--filter", default=None, help="以 glob 篩選 cell_id")
    parser.add_argument("--ablation", action="store_true", help="改看 §6 的消融格位")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.check:
        spaces = [feature_spaces.PROTOCOL_SPACE]
    else:
        spaces = list(feature_spaces.ROBUST_SPACES) if args.all_spaces else list(dict.fromkeys(args.space or []))
        if not spaces:
            parser.error("要指定 --space NAME（可重複）或 --all-spaces")

    profile = get_profile(args.smoke)
    cells = select(build_ablation_matrix(profile.evaluation) if args.ablation else build_matrix(profile.evaluation), args.filter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"matrix  : {'消融' if args.ablation else '主矩陣'} {len(cells)} 格" + (f"（--filter {args.filter}）" if args.filter else ""))
    print(f"spaces  : {', '.join(spaces)}")
    print(f"output  : {ROBUSTNESS_DIR}")
    print(f"device  : {device}")
    print()

    if args.list:
        return do_list(cells, spaces, ablation=args.ablation, smoke=args.smoke)
    if args.missing:
        return do_missing(cells, spaces, ablation=args.ablation, smoke=args.smoke)
    if args.check:
        return do_check(cells, ablation=args.ablation)
    if args.dry_run:
        return do_dry_run(cells, spaces, profile, device, ablation=args.ablation, smoke=args.smoke)

    real_test = load_split("test", device=device)
    protocol_judge = feature_spaces.load_space(feature_spaces.PROTOCOL_SPACE, profile, device)
    for space_name in spaces:
        print(f"=== {space_name} ===")
        counts = rescore_space(
            space_name, cells, profile, device,
            ablation=args.ablation, real_test=real_test, protocol_judge=protocol_judge, smoke=args.smoke,
        )
        print(
            f"寫入 {counts['written']} 份，已存在 {counts['existing']} 份，跳過 {counts['skipped']} 份，"
            f"{counts['seconds']:.0f} 秒"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
