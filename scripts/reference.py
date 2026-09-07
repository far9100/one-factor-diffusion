# 參考數值：judge、真實天花板、指標健全性檢查（plan.md §3.4、§4.7、§5 Phase 1／Phase 2）。
"""所有比較的刻度都來自這裡。

沒有這些參考線，TSTR 的數字是沒有意義的：92% 是好是壞，取決於同樣資料量下
真實影像能到多少（真實天花板），以及一個看過完整訓練集的分類器能到多少（judge）。

Phase 1 只實作 `--judge`；`--ceiling` 與 `--sanity` 屬於 §5 Phase 2。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile
from genlab.data import load_split
from genlab.eval.classifier_metrics import evaluate_classifier, train_classifier
from genlab.training import CHECKPOINT_DIR
from genlab.utils import metadata_block, setup_runtime, timed, utc_timestamp, write_json


REFERENCE_DIR = Path("results/reference")


def build_judge(profile, device: torch.device) -> int:
    """在完整真實訓練集上訓練 judge，寫出 checkpoint 與參考 JSON。"""
    start = utc_timestamp()
    cfg = profile.judge

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    if profile.smoke:
        # smoke 用小子集，且不下載額外資料；門檻也會關掉（見 config.smoke_profile）。
        from genlab.data import per_class_subset

        train_split = per_class_subset(train_split, 32, seed=cfg.seed)
        test_split = per_class_subset(test_split, 16, seed=cfg.seed)

    print(f"train set : {len(train_split)} 張")
    print(f"test set  : {len(test_split)} 張")
    print(f"recipe    : {cfg.epochs} epochs, batch {cfg.batch_size}, lr {cfg.lr}, cosine {cfg.cosine_decay}, seed {cfg.seed}")

    print("\n=== 訓練 judge ===")
    with timed() as clock:
        model, summary = train_classifier(
            train_split,
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            device=device,
            cosine_decay=cfg.cosine_decay,
            config=profile.classifier,
            verbose=True,
        )

    train_eval = evaluate_classifier(model, train_split)
    test_eval = evaluate_classifier(model, test_split)

    print("\n=== 結果 ===")
    print(f"train accuracy : {train_eval['accuracy']:.4f}")
    print(f"test accuracy  : {test_eval['accuracy']:.4f}")
    print(f"per class      : {[round(v, 4) for v in test_eval['per_class']]}")
    print(f"seconds        : {clock['seconds']:.1f}")

    payload = {
        "kind": "judge",
        "test_accuracy": test_eval["accuracy"],
        "test_per_class": test_eval["per_class"],
        "test_confusion": test_eval["confusion"],
        "train_accuracy": train_eval["accuracy"],
        "train_seconds": clock["seconds"],
        "params": sum(p.numel() for p in model.parameters()),
        **summary,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            checkpoint=str(CHECKPOINT_DIR / "judge.pt"),
        ),
    }

    if profile.smoke:
        print("\nsmoke 模式：不寫入 checkpoint 或 JSON")
        return 0

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": profile.classifier, "seed": cfg.seed}, CHECKPOINT_DIR / "judge.pt")
    write_json(REFERENCE_DIR / "judge.json", payload, overwrite=True)
    print(f"已寫入 {CHECKPOINT_DIR / 'judge.pt'} 與 {REFERENCE_DIR / 'judge.json'}")

    # §4.5：judge 的測試準確率必須 ≥ 99.0%。它是 TRTS 的裁判也是 FD／PRDC 的
    # 特徵空間，如果它本身分不清數字，後面所有次要指標都失去意義。
    if cfg.enforce_min_accuracy and test_eval["accuracy"] < cfg.min_test_accuracy:
        print(f"\nFAIL: judge 測試準確率 {test_eval['accuracy']:.4f} 低於門檻 {cfg.min_test_accuracy}")
        return 1
    return 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生參考數值")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--ceiling", action="store_true")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not (args.judge or args.ceiling or args.sanity or args.all):
        parser.error("至少要指定 --judge、--ceiling、--sanity 或 --all 其中之一")

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")
    print()

    if args.ceiling or args.sanity or args.all:
        raise NotImplementedError("--ceiling 與 --sanity 屬於 §5 Phase 2，尚未實作")

    return build_judge(profile, device)


if __name__ == "__main__":
    raise SystemExit(main())
