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
from genlab.data import load_split, per_class_subset
from genlab.eval.classifier_metrics import evaluate_classifier, load_judge, train_classifier, tstr
from genlab.eval.feature_metrics import feature_stats, frechet_distance, prdc_per_class
from genlab.eval.memorization import calibrate
from genlab.matrix import (
    memorization_split_seed,
    real_ceiling_subset_seed,
    real_ceiling_tstr_seed,
)
from genlab.nn.classifier import embed
from genlab.training import CHECKPOINT_DIR
from genlab.utils import (
    derive_seed,
    metadata_block,
    setup_runtime,
    timed,
    utc_timestamp,
    write_json,
)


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


def build_ceiling(profile, device: torch.device) -> int:
    """真實天花板：同一套 TSTR 配方跑在**真實**訓練子集上（§4.7 第 1 項）。

    這是所有 TSTR 數字的刻度。生成資料的 TSTR 只有跟它比才有意義——
    「0.96」本身說明不了什麼，「距離真實資料能達到的 0.98 還差 2 pp」才說明得了。

    三個索引各自有自己的子集種子與 TSTR 種子（§4.8）：索引若不進種子鍵，
    三次會抽到同一個子集、std 恆為 0，而那個 0 看起來只像是「真實資料很穩定」。

    另外量一列 real-vs-real：1000/類的訓練子集對真實測試集的 FD 與 PRDC。
    那是 10,000 對 10,000，與每個格位的規模相同，所以它就是 §4.7 第 3 項指定的
    有限樣本地板——F8 的 n = 10,000 操作點取自這裡。
    """
    start = utc_timestamp()
    cfg = profile.evaluation

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)

    per_class = cfg.images_per_class
    print(f"real ceiling：每類 {per_class} 張真實訓練影像，索引 0/1/2")

    runs = []
    for index in (0, 1, 2):
        subset = per_class_subset(train_split, per_class, seed=real_ceiling_subset_seed(index))
        with timed() as clock:
            out = tstr(
                subset, test_split,
                epochs=cfg.tstr_epochs, lr=cfg.tstr_lr, batch_size=cfg.tstr_batch_size,
                seed=real_ceiling_tstr_seed(index), device=device,
                cosine_decay=cfg.tstr_cosine_decay, config=profile.classifier,
            )
        out["index"] = index
        out["seconds"] = clock["seconds"]
        runs.append(out)
        print(f"  索引 {index}: TSTR {out['accuracy']:.4f}（{clock['seconds']:.1f} 秒）")

    accuracies = [r["accuracy"] for r in runs]
    mean = sum(accuracies) / len(accuracies)
    std = (sum((a - mean) ** 2 for a in accuracies) / (len(accuracies) - 1)) ** 0.5

    # real-vs-real：與格位同規模（10,000 對 10,000）的有限樣本地板。
    subset = per_class_subset(train_split, per_class, seed=real_ceiling_subset_seed(0))
    with torch.no_grad():
        subset_features = embed(judge, subset.images)
        test_features = embed(judge, test_split.images)
    mu_test, sigma_test = feature_stats(test_features, ridge=cfg.fd_ridge)
    mu_sub, sigma_sub = feature_stats(subset_features, ridge=cfg.fd_ridge)
    real_vs_real = {
        "n_per_side": int(subset.images.shape[0]),
        "fd": frechet_distance(mu_test, sigma_test, mu_sub, sigma_sub),
        "prdc": prdc_per_class(
            subset_features, subset.labels, test_features, test_split.labels, k=cfg.prdc_k
        ),
    }
    judge_test = evaluate_classifier(judge, test_split)

    print(f"\nreal ceiling : {mean:.4f} ± {std:.4f}")
    print(f"judge test   : {judge_test['accuracy']:.4f}")
    print(f"real-vs-real : FD {real_vs_real['fd']:.4f}（{real_vs_real['n_per_side']} 對 {len(test_split)}）")
    print(f"               density {real_vs_real['prdc']['density']:.4f}，coverage {real_vs_real['prdc']['coverage']:.4f}")

    payload = {
        "kind": "real_ceiling",
        "accuracy_mean": mean,
        "accuracy_std": std,
        "runs": runs,
        "judge_test_accuracy": judge_test["accuracy"],
        "judge_test_per_class": judge_test["per_class"],
        "real_vs_real": real_vs_real,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "real_ceiling.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'real_ceiling.json'}")
    return 0


def build_sanity(profile, device: torch.device) -> int:
    """指標本身的健全性檢查（§5 Phase 2 任務 3、§4.8）。

    每個指標都拿「答案已知」的輸入跑一次：真實對真實的 FD 應該小、雜訊對真實應該大、
    真實對真實的 PRDC 應該接近 1、測試集自己的記憶化率應該接近 1%。
    這四個數字若有任何一個不對，格位的數字就不必看了。

    `fd_floor` 量的是 FD 的有限樣本偏差如何隨 n 下降。FD 對樣本數有系統性的正偏差，
    所以「A 的 FD 比 B 高」只有在差距明顯高於這個地板時才有意義。
    """
    start = utc_timestamp()
    cfg = profile.evaluation

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)

    with torch.no_grad():
        test_features = embed(judge, test_split.images)

    def fd_between(a: torch.Tensor, b: torch.Tensor) -> float:
        mu_a, sigma_a = feature_stats(a, ridge=cfg.fd_ridge)
        mu_b, sigma_b = feature_stats(b, ridge=cfg.fd_ridge)
        return frechet_distance(mu_a, sigma_a, mu_b, sigma_b)

    # --- 測試集兩個互斥半邊的 FD ---
    generator = torch.Generator(device="cpu").manual_seed(derive_seed("sanity|halves"))
    order = torch.randperm(len(test_split), generator=generator).to(device)
    half = len(test_split) // 2
    fd_half = fd_between(test_features[order[:half]], test_features[order[half:]])

    # --- 雜訊對真實 ---
    noise_generator = torch.Generator(device=device).manual_seed(derive_seed("sanity|noise"))
    noise = torch.rand(
        (len(test_split), 1, 28, 28), generator=noise_generator, device=device
    ) * 2.0 - 1.0
    with torch.no_grad():
        noise_features = embed(judge, noise)
    fd_noise = fd_between(test_features, noise_features)

    # --- 真實對真實的 PRDC（兩個互斥半邊）---
    prdc_real = prdc_per_class(
        test_features[order[:half]], test_split.labels[order[:half]],
        test_features[order[half:]], test_split.labels[order[half:]],
        k=cfg.prdc_k,
    )

    # --- 記憶化：τ_mem 的校準與另一半上的 null rate ---
    memorization = calibrate(
        test_split.images, train_split.images,
        percentile=cfg.mem_percentile, split_fraction=cfg.mem_calibration_split,
        seed=memorization_split_seed(), bins=cfg.mem_hist_bins, hist_max=cfg.mem_hist_max,
    )

    # --- FD 的有限樣本地板：互斥子集，每個 n 取三次種子平均 ---
    fd_floor = {}
    for n in (500, 1000, 2000, 5000):
        if 2 * n > len(test_split):
            continue
        values = []
        for draw in range(3):
            g = torch.Generator(device="cpu").manual_seed(derive_seed(f"fd_floor|n{n}|d{draw}"))
            pick = torch.randperm(len(test_split), generator=g)[: 2 * n].to(device)
            values.append(fd_between(test_features[pick[:n]], test_features[pick[n:]]))
        fd_floor[str(n)] = {"mean": sum(values) / len(values), "draws": values}
        print(f"  fd_floor n={n:<5} {fd_floor[str(n)]['mean']:.4f}")

    print(f"\nFD 測試集兩半      : {fd_half:.4f}（應該小）")
    print(f"FD 雜訊對真實      : {fd_noise:.4f}（應該大）")
    print(f"PRDC 真實對真實    : density {prdc_real['density']:.4f}，coverage {prdc_real['coverage']:.4f}（應接近 1）")
    print(f"τ_mem              : {memorization['tau']:.4f}")
    print(f"null rate          : {memorization['null_rate'] * 100:.3f} %（應接近 1%）")

    payload = {
        "kind": "metric_sanity",
        "fd_real_vs_real_halves": fd_half,
        "fd_noise_vs_real": fd_noise,
        "prdc_real_vs_real": prdc_real,
        "tau": memorization["tau"],
        "null_rate": memorization["null_rate"],
        "null_hist": memorization["null_hist"],
        "calibration_count": memorization["calibration_count"],
        "measurement_count": memorization["measurement_count"],
        "fd_floor": fd_floor,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "metric_sanity.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'metric_sanity.json'}")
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

    # 逐旗標分派。順序固定為 judge → ceiling → sanity：後兩者都要載入 judge 的權重，
    # 所以 --all 必須先把它訓練出來。任何一步非零就停下並回傳該碼。
    steps = []
    if args.judge or args.all:
        steps.append(("judge", build_judge))
    if args.ceiling or args.all:
        steps.append(("ceiling", build_ceiling))
    if args.sanity or args.all:
        steps.append(("sanity", build_sanity))

    for name, build in steps:
        print(f"\n=== {name} ===")
        code = build(profile, device)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
