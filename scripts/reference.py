# 參考數值：judge、真實天花板、指標健全性檢查、訓練目標的損失地板；Phase 8 的二值化參考、GAN 探針的 null 與模糊參考，Phase 9 的穩健性空間（plan.md §3.4、§4.7、§4.8）。
"""所有比較的刻度都來自這裡。

沒有這些參考線，TSTR 的數字是沒有意義的：92% 是好是壞，取決於同樣資料量下
真實影像能到多少（真實天花板），以及一個看過完整訓練集的分類器能到多少（judge）。

模式：`--judge` 訓練 judge；`--ceiling`、`--sanity`、`--binarise`、`--probe-null` 與 `--blur` 需要 judge；`--floors` 給 F6 用，
是唯一不需要 judge 的一項（`eps_latent` 那一格則要有 `ae_s0.pt`）；`--all` 依序跑以上全部。Phase 9 的 `--robust-spaces`
不在 `--all` 裡：它訓練兩個穩健性 judge、擬合像素 PCA，並算五個特徵空間各自的參考列（要先有 `ae_s1.pt`）。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.baselines.gan import (
    FD_DRIFT_BASE_THRESHOLD,
    FD_STABILITY_WINDOW,
    PROBE_NULL_REPETITIONS,
)
from genlab.config import get_profile
from genlab.data import load_split, per_class_subset
from genlab.diffusion.latent import load_latent_wrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval import feature_spaces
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
    REFERENCE_DIR,
    ROBUSTNESS_REFERENCE_DIR,
    TRAIN_RESULTS_DIR,
    derive_seed,
    metadata_block,
    read_json,
    setup_runtime,
    timed,
    utc_timestamp,
    write_json,
)




def train_judge_network(profile, device: torch.device, *, seed: int, classifier_config) -> tuple[torch.nn.Module, dict]:
    """judge 的訓練配方（§4.5）：完整真實訓練集與 judge 的 epoch、lr、batch，回傳 (模型, 紀錄)。

    `--judge` 用協定的種子與架構訓練協定 judge；`--robust-spaces`（Phase 9）用同一個函式訓練 `judge_s1`
    （換種子）與 `judge_f64`（換特徵維度），三者的差別因此只可能來自那一個被改掉的設定。
    """
    cfg = profile.judge
    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    if profile.smoke:
        # smoke 用小子集，且不下載額外資料；門檻也會關掉（見 config.smoke_profile）。
        train_split = per_class_subset(train_split, 32, seed=cfg.seed)
        test_split = per_class_subset(test_split, 16, seed=cfg.seed)

    print(f"train set : {len(train_split)} 張")
    print(f"test set  : {len(test_split)} 張")
    print(
        f"recipe    : {cfg.epochs} epochs, batch {cfg.batch_size}, lr {cfg.lr}, cosine {cfg.cosine_decay}, "
        f"seed {seed}, feature_dim {classifier_config.feature_dim}"
    )

    print("\n=== 訓練 judge ===")
    with timed() as clock:
        model, summary = train_classifier(
            train_split,
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            seed=seed,
            device=device,
            cosine_decay=cfg.cosine_decay,
            config=classifier_config,
            verbose=True,
        )

    train_eval = evaluate_classifier(model, train_split)
    test_eval = evaluate_classifier(model, test_split)

    print("\n=== 結果 ===")
    print(f"train accuracy : {train_eval['accuracy']:.4f}")
    print(f"test accuracy  : {test_eval['accuracy']:.4f}")
    print(f"per class      : {[round(v, 4) for v in test_eval['per_class']]}")
    print(f"seconds        : {clock['seconds']:.1f}")

    record = {
        "test_accuracy": test_eval["accuracy"],
        "test_per_class": test_eval["per_class"],
        "test_confusion": test_eval["confusion"],
        "train_accuracy": train_eval["accuracy"],
        "train_seconds": clock["seconds"],
        "params": sum(p.numel() for p in model.parameters()),
        **summary,
    }
    return model, record


def build_judge(profile, device: torch.device) -> int:
    """在完整真實訓練集上訓練 judge，寫出 checkpoint 與參考 JSON。"""
    start = utc_timestamp()
    cfg = profile.judge
    model, record = train_judge_network(profile, device, seed=cfg.seed, classifier_config=profile.classifier)

    payload = {
        "kind": "judge",
        **record,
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

    # §4.5：judge 的測試準確率要達到 profile 的門檻（MNIST 99.0%，CIFAR-10 主資料集 0.80；另外兩個 CIFAR-10
    # 目錄只記錄不擋）。它是 TRTS 的裁判也是 FD／PRDC 的特徵空間，如果它本身分不清類別，後面所有次要指標都失去意義。
    if cfg.enforce_min_accuracy and record["test_accuracy"] < cfg.min_test_accuracy:
        print(f"\nFAIL: judge 測試準確率 {record['test_accuracy']:.4f} 低於門檻 {cfg.min_test_accuracy}")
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
        (len(test_split), *profile.data.image_shape), generator=noise_generator, device=device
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
    # Phase 11：`mem_hist_max` 的規則讀兩半合併的最近鄰距離的某個分位數（plan.md §4.7 第 7 項）；每次都算、都記，
    # 只有 CIFAR-10 的 profile 用它訂上界。上界還沒訂（None）時 `null_hist` 記 None。
    rule_quantile = profile.pilot.mem_hist_quantile
    memorization = calibrate(
        test_split.images, train_split.images,
        percentile=cfg.mem_percentile, split_fraction=cfg.mem_calibration_split,
        seed=memorization_split_seed(), bins=cfg.mem_hist_bins, hist_max=cfg.mem_hist_max,
        distance_quantiles=tuple(dict.fromkeys((0.5, 0.99, rule_quantile))),
    )
    rule_distance = memorization["distance_quantiles"][str(rule_quantile)]
    mem_hist_max_rule = {
        "quantile": rule_quantile,
        "distance": rule_distance,
        "value": float(math.ceil(rule_distance)),
        "profile_value": cfg.mem_hist_max,
        "definition": "nearest-neighbour L2 distance ([0, 1] scale) from all real test images to the training set; quantile rounded up to an integer",
    }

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
    quantiles = memorization["distance_quantiles"]
    print(
        "最近鄰距離         : "
        + "、".join(f"q{key} {value:.3f}" for key, value in quantiles.items() if key not in ("max", "n"))
        + f"、max {quantiles['max']:.3f}（{quantiles['n']} 張真實測試影像）"
    )
    print(
        f"mem_hist_max 規則  : 第 {rule_quantile * 100:g} 百分位 {rule_distance:.3f} 無條件進位 → {mem_hist_max_rule['value']:g}"
        f"（profile 目前是 {cfg.mem_hist_max}）"
    )

    payload = {
        "kind": "metric_sanity",
        "fd_real_vs_real_halves": fd_half,
        "fd_noise_vs_real": fd_noise,
        "prdc_real_vs_real": prdc_real,
        "tau": memorization["tau"],
        "null_rate": memorization["null_rate"],
        "null_hist": memorization["null_hist"],
        "mem_hist_bins": cfg.mem_hist_bins,
        "mem_hist_max": cfg.mem_hist_max,
        "calibration_count": memorization["calibration_count"],
        "measurement_count": memorization["measurement_count"],
        "nn_distance_quantiles": memorization["distance_quantiles"],
        "mem_hist_max_rule": mem_hist_max_rule,
        "fd_floor": fd_floor,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "metric_sanity.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'metric_sanity.json'}")
    return 0


# --------------------------------------------------------------------------------------
# 訓練目標的「內容盲」地板
# --------------------------------------------------------------------------------------

FLOOR_DEFINITION = (
    "MSE of the best predictor of the target that is linear in x_t and knows only each "
    "coordinate's marginal mean and variance, averaged over coordinates and t."
)

# σ² 低於這個門檻的座標視為常數（MNIST 的黑色邊框）。
CONSTANT_VARIANCE = 1e-4

# velocity 對 t 取平均用的格點數。t ~ U[0, 1)，所以取左端點、不含 1。
VELOCITY_GRID = 10_000

# 逐 t 展開會得到 (格點數, 座標數) 的張量，像素空間是 10000 × 784 個 float64；
# 分塊累加把峰值壓在一個塊裡，數值上與一次算完相同（每塊的和最後才除以總數）。
FLOOR_CHUNK = 500


def eps_floor(variance: torch.Tensor, alphas_cumprod: torch.Tensor) -> float:
    """ε 目標的地板。

    x_t = √ᾱ·x_0 + √(1−ᾱ)·ε，所以 Var(x_t) = ᾱσ² + (1−ᾱ)、Cov(ε, x_t) = √(1−ᾱ)，
    代進 Var(target) − Cov²/Var(x_t) 化簡成 **ᾱσ² / (ᾱσ² + 1 − ᾱ)**。

    這個式子直接說明了為什麼 ε 在 MNIST 上特別好預測：σ² = 0 的座標（常數背景）
    地板恰好是 0——那裡的 ε 可以由 x_t 精確反解。σ² = 1 時化簡成 ᾱ 本身。
    """
    total = 0.0
    count = 0
    flat = variance.reshape(-1).to(torch.float64)
    for start in range(0, alphas_cumprod.shape[0], FLOOR_CHUNK):
        a = alphas_cumprod[start : start + FLOOR_CHUNK].to(torch.float64).unsqueeze(1)
        block = a * flat / (a * flat + (1.0 - a))
        total += float(block.sum())
        count += block.numel()
    return total / count


def velocity_floor(variance: torch.Tensor, grid: torch.Tensor) -> float:
    """velocity 目標的地板。

    x_t = (1−t)·x_0 + t·x_1（x_0 是雜訊、x_1 是資料），u = x_1 − x_0，於是
    Var(u) = σ²+1、Var(x_t) = (1−t)² + t²σ²、Cov(u, x_t) = tσ² − (1−t)。

    σ² = 1 時逐 t 化簡成 1 / (2t² − 2t + 1)，它在 [0, 1] 上的積分恰好是 π/2；
    `tests/test_floors.py` 拿這個閉合解當驗算。
    """
    total = 0.0
    count = 0
    flat = variance.reshape(-1).to(torch.float64)
    for start in range(0, grid.shape[0], FLOOR_CHUNK):
        t = grid[start : start + FLOOR_CHUNK].to(torch.float64).unsqueeze(1)
        var_xt = (1.0 - t) ** 2 + t**2 * flat
        cov = t * flat - (1.0 - t)
        # σ² = 0 且 t → 1 時分子分母同時趨近 0；夾一個下界避免 0/0。
        block = (flat + 1.0) - cov**2 / var_xt.clamp_min(1e-300)
        total += float(block.sum())
        count += block.numel()
    return total / count


def _coordinate_stats(values: torch.Tensor) -> dict:
    """逐座標的邊際變異數摘要。第 0 維是樣本。"""
    variance = values.to(torch.float64).var(dim=0, unbiased=False)
    return {
        "variance": variance,
        "per_coordinate_variance_mean": float(variance.mean()),
        "constant_fraction": float((variance < CONSTANT_VARIANCE).to(torch.float64).mean()),
    }


def build_floors(profile, device: torch.device) -> int:
    """三個訓練目標的內容盲地板（§4.8 的 `loss_floors.json`）。

    為什麼需要它：F6 的四個面板是四個不同的訓練目標，損失的**水平**完全不可比。
    地板給每一格一把自己的尺——模型損失除以自己的地板，量的是「這個目標在邊際統計
    之外還剩多少結構可學」，**不是模型品質**：逐座標恰為 N(0, 1) 的目標，
    再完美的模型也停在 100 %。

    地板只依賴資料的邊際統計與排程，不依賴任何訓練結果，所以它比模型數字穩定得多。
    """
    start = utc_timestamp()
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    alphas_cumprod = schedule.alphas_cumprod.to(torch.float64)
    grid = torch.linspace(0.0, 1.0, VELOCITY_GRID + 1, dtype=torch.float64)[:-1]

    train_split = load_split("train", device="cpu")
    pixel = _coordinate_stats(train_split.images)

    payload_pixel = {
        "floor": eps_floor(pixel["variance"], alphas_cumprod),
        "per_coordinate_variance_mean": pixel["per_coordinate_variance_mean"],
        "constant_fraction": pixel["constant_fraction"],
    }
    payload_velocity = {
        "floor": velocity_floor(pixel["variance"], grid),
        "per_coordinate_variance_mean": pixel["per_coordinate_variance_mean"],
        "constant_fraction": pixel["constant_fraction"],
    }

    # 潛空間需要第一階段的權重。`reproduce.sh` 的階段順序是 reference → ae，
    # 所以第一次跑時它還不存在；記 null 而不是失敗，等 ae 階段跑完再跑一次。
    prefix = "smoke_" if profile.smoke else ""
    ae_path = CHECKPOINT_DIR / f"{prefix}ae_s0.pt"
    payload_latent = None
    if ae_path.exists():
        wrapper = load_latent_wrapper(ae_path, profile.ae, device)
        images = train_split.images.to(device)
        generator = torch.Generator(device=device).manual_seed(derive_seed("reference|floors"))
        chunks = []
        for begin in range(0, images.shape[0], 1000):
            # 與訓練時同樣走 posterior 取樣再乘 scale_factor（§4.4），
            # 取均值會低估變異數，地板就不是擴散實際面對的那個目標的地板。
            chunks.append(
                wrapper.encode(images[begin : begin + 1000], sample=True, generator=generator).cpu()
            )
        latent = _coordinate_stats(torch.cat(chunks))
        payload_latent = {
            "floor": eps_floor(latent["variance"], alphas_cumprod),
            "per_coordinate_variance_mean": latent["per_coordinate_variance_mean"],
            "constant_fraction": latent["constant_fraction"],
            "scale_factor": wrapper.scale_factor,
        }
    else:
        print(f"缺少 {ae_path}，eps_latent 記為 null（ae 階段跑完後再跑一次 --floors）")

    mean_alpha_bar = float(alphas_cumprod.mean())
    print(f"mean(ᾱ)          : {mean_alpha_bar:.4f}")
    print(f"ε／像素          : {payload_pixel['floor']:.4f}"
          f"（逐座標 σ² 均值 {payload_pixel['per_coordinate_variance_mean']:.4f}，"
          f"常數座標 {payload_pixel['constant_fraction'] * 100:.1f} %）")
    if payload_latent is not None:
        print(f"ε／潛空間        : {payload_latent['floor']:.4f}"
              f"（逐座標 σ² 均值 {payload_latent['per_coordinate_variance_mean']:.4f}，"
              f"scale_factor {payload_latent['scale_factor']:.4f}）")
    print(f"velocity／像素   : {payload_velocity['floor']:.4f}")

    payload = {
        "kind": "loss_floors",
        "definition": FLOOR_DEFINITION,
        "mean_alpha_bar": mean_alpha_bar,
        "constant_variance_threshold": CONSTANT_VARIANCE,
        "t_grid": {
            "eps": f"t = 0..{profile.schedule.num_timesteps - 1}",
            "velocity": f"uniform grid of {VELOCITY_GRID} points on [0, 1)",
        },
        "eps_pixel": payload_pixel,
        "eps_latent": payload_latent,
        "velocity_pixel": payload_velocity,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "loss_floors.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'loss_floors.json'}")
    return 0


@torch.no_grad()
def binarise_shift_row(space, test_split, cfg, device, *, classifier: bool) -> dict:
    """E 家族的域偏移地板在一個特徵空間裡的版本：動態二值化一次的測試集對灰階的測試集（固定的種子鍵）。

    `build_binarise` 用它算協定 judge 的 `binarise_shift.json`，`build_robust_spaces` 用它算其他四個空間；
    只有分類器空間記「讀二值化影像的準確率」。
    """
    from genlab.baselines.vae import dynamic_binarise, to_unit
    from genlab.nn.classifier import accuracy, predict

    generator = torch.Generator(device=device).manual_seed(derive_seed(BINARISE_SHIFT_KEY))
    binarised_test = dynamic_binarise(to_unit(test_split.images), generator) * 2.0 - 1.0
    grey_features = embed(space, test_split.images)
    binarised_features = embed(space, binarised_test)
    mu_grey, sigma_grey = feature_stats(grey_features, ridge=cfg.fd_ridge)
    mu_bin, sigma_bin = feature_stats(binarised_features, ridge=cfg.fd_ridge)
    row = {
        "n": int(len(test_split)),
        "seed_key": BINARISE_SHIFT_KEY,
        "seed": derive_seed(BINARISE_SHIFT_KEY),
        "fd": frechet_distance(mu_grey, sigma_grey, mu_bin, sigma_bin),
        "prdc": prdc_per_class(
            binarised_features, test_split.labels, grey_features, test_split.labels, k=cfg.prdc_k
        ),
    }
    if classifier:
        row["judge_accuracy"] = accuracy(predict(space, binarised_test), test_split.labels)
    return row


def build_binarise(profile, device: torch.device) -> int:
    """E 家族的兩個參考數字（§4.7；CHANGELOG 2026-09-14-12）。

    設定 E 在動態二值化的資料上訓練，生成影像卻與灰階的真實資料比。這裡把「資料表示法本身」
    造成的偏差量出來：(a) 把真實測試集動態二值化一次，算它對灰階真實測試集的 FD／PRDC 與 judge 的
    準確率——那是 E 在 judge 空間裡的域偏移地板；(b) 用動態二值化的真實訓練影像（每類 1000 張，
    與真實天花板同一批子集與種子）跑同一套 TSTR 配方——那是 E 的 TSTR 天花板。
    兩者都只差「二值化」這一個變因。
    """
    from genlab.baselines.vae import dynamic_binarise, to_unit
    from genlab.data import Split

    start = utc_timestamp()
    cfg = profile.evaluation
    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)

    # (a) 域偏移地板：二值化的測試集對灰階的測試集
    shift = {
        "kind": "binarise_shift",
        **binarise_shift_row(judge, test_split, cfg, device, classifier=True),
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    print(f"二值化測試集對灰階測試集：FD {shift['fd']:.4f}，density {shift['prdc']['density']:.4f}，"
          f"coverage {shift['prdc']['coverage']:.4f}，judge 讀二值化影像 {shift['judge_accuracy']:.4f}")

    # (b) 二值化的 TSTR 天花板：與真實天花板同一批子集、同一個 TSTR 種子，只多一次二值化
    per_class = cfg.images_per_class
    runs = []
    for index in (0, 1, 2):
        subset = per_class_subset(train_split, per_class, seed=real_ceiling_subset_seed(index))
        key = f"reference|binarize|train|i{index}"
        binarised = dynamic_binarise(to_unit(subset.images), torch.Generator(device=device).manual_seed(derive_seed(key)))
        with timed() as clock:
            out = tstr(
                Split(images=binarised * 2.0 - 1.0, labels=subset.labels), test_split,
                epochs=cfg.tstr_epochs, lr=cfg.tstr_lr, batch_size=cfg.tstr_batch_size,
                seed=real_ceiling_tstr_seed(index), device=device,
                cosine_decay=cfg.tstr_cosine_decay, config=profile.classifier,
            )
        out["index"] = index
        out["seconds"] = clock["seconds"]
        out["binarize_seed_key"] = key
        runs.append(out)
        print(f"  索引 {index}: 二值化訓練影像的 TSTR {out['accuracy']:.4f}（{clock['seconds']:.1f} 秒）")
    accuracies = [r["accuracy"] for r in runs]
    mean = sum(accuracies) / len(accuracies)
    std = (sum((a - mean) ** 2 for a in accuracies) / (len(accuracies) - 1)) ** 0.5
    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    grey_mean = read_json(ceiling_path).get("accuracy_mean") if ceiling_path.exists() else None
    ceiling = {
        "kind": "binarise_ceiling",
        "accuracy_mean": mean,
        "accuracy_std": std,
        "runs": runs,
        "grey_ceiling_mean": grey_mean,
        "gap_pp": (mean - grey_mean) * 100.0 if grey_mean is not None else None,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    print(f"二值化的 TSTR 天花板：{mean:.4f} ± {std:.4f}"
          + (f"（灰階天花板 {grey_mean:.4f}，差 {ceiling['gap_pp']:+.2f} pp）" if grey_mean is not None else ""))

    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "binarise_shift.json", shift, overwrite=True)
    write_json(REFERENCE_DIR / "binarise_ceiling.json", ceiling, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'binarise_shift.json'} 與 {REFERENCE_DIR / 'binarise_ceiling.json'}")
    return 0


def probe_null_statistics(
    reference_features: torch.Tensor,
    pool_features: torch.Tensor,
    *,
    n_probe: int,
    sequence_length: int,
    repetitions: int,
    ridge: float,
    generator: torch.Generator,
) -> dict:
    """GAN 探針的 null 分布（§5 Phase 8 的 G-F(iii)；CHANGELOG 2026-09-14-20）。

    參考集固定（與訓練時的探針相同：真實測試集的特徵），從 `pool_features`（其餘的真實影像）獨立抽
    `sequence_length` 個 `n_probe` 張的子集、各算一次對參考集的 FD，得到一條「假 epoch 序列」——
    一個完美的生成器在探針上也只能長這樣。對它算兩個統計量：A = (max − min)/mean（原門檻），
    B = |mean(後半) − mean(前半)|/mean（漂移量）；重複 `repetitions` 次，回中位數與第 95 百分位。
    實際的探針跨 epoch 共用同一批 z 與標籤，抖動比獨立抽樣小，所以這個 null 是保守的。
    """
    mu_ref, sigma_ref = feature_stats(reference_features, ridge=ridge)
    n_pool = pool_features.shape[0]
    half = sequence_length // 2
    a_values: list[float] = []
    b_values: list[float] = []
    fd_values: list[float] = []
    for _ in range(repetitions):
        sequence = []
        for _ in range(sequence_length):
            index = torch.randperm(n_pool, generator=generator)[:n_probe].to(pool_features.device)
            mu, sigma = feature_stats(pool_features[index], ridge=ridge)
            sequence.append(frechet_distance(mu_ref, sigma_ref, mu, sigma))
        mean = sum(sequence) / len(sequence)
        a_values.append((max(sequence) - min(sequence)) / mean)
        b_values.append(abs(sum(sequence[half:]) / (len(sequence) - half) - sum(sequence[:half]) / half) / mean)
        fd_values.extend(sequence)

    def quantile(values: list[float], p: float) -> float:
        ordered = sorted(values)
        k = min(len(ordered) - 1, max(0, int(math.ceil(p * len(ordered))) - 1))
        return ordered[k]

    fd_mean = sum(fd_values) / len(fd_values)
    fd_std = (sum((v - fd_mean) ** 2 for v in fd_values) / max(len(fd_values) - 1, 1)) ** 0.5
    return {
        "n_probe": int(n_probe),
        "sequence_length": int(sequence_length),
        "repetitions": int(repetitions),
        "fd_mean": fd_mean,
        "fd_std": fd_std,
        "statistic_a": {"median": quantile(a_values, 0.5), "q95": quantile(a_values, 0.95), "values": a_values},
        "statistic_b": {"median": quantile(b_values, 0.5), "q95": quantile(b_values, 0.95), "values": b_values},
    }


def build_probe_null(profile, device: torch.device) -> int:
    """`results/reference/probe_null.json`：GAN 探針（2,000 張對真實測試集）的 null 分布與探針自己的地板。

    null 的每個假 epoch 獨立重抽 2,000 張真實影像；實際探針的 z 與標籤跨 epoch 固定，沒有這項抽樣雜訊，
    所以 null 只是抽樣雜訊的上界，不定 G-F(iii) 的門檻（作者 2026-09-14 的最後裁決：B ≤ 0.10）。
    null 的 FD 均值是完美生成器在這個探針上的值，訓練摘要的 `probe_fd_floor` 讀它；
    `metric_sanity.json` 的 2,000 對 2,000 地板規模不同，只抄一份作參考。
    """
    start = utc_timestamp()
    cfg = profile.evaluation
    n_probe = profile.gan.fd_probe_samples
    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
    with torch.no_grad():
        reference = embed(judge, test_split.images)
        pool = embed(judge, train_split.images)
    seed_key = "probe_null"
    stats = probe_null_statistics(
        reference, pool, n_probe=n_probe, sequence_length=FD_STABILITY_WINDOW, repetitions=PROBE_NULL_REPETITIONS,
        ridge=cfg.fd_ridge, generator=torch.Generator(device="cpu").manual_seed(derive_seed(seed_key)),
    )
    sanity_path = REFERENCE_DIR / "metric_sanity.json"
    floor_2000 = (read_json(sanity_path).get("fd_floor") or {}).get("2000", {}).get("mean") if sanity_path.exists() else None
    print(f"探針 null：{stats['repetitions']} 次 × {stats['sequence_length']} 個 {n_probe} 張子集對 {len(test_split)} 張測試集，"
          f"FD {stats['fd_mean']:.3f} ± {stats['fd_std']:.3f}（探針的地板；2,000 對 2,000 的 {floor_2000} 只作參考）")
    print(f"  A = (max − min)/mean：中位數 {stats['statistic_a']['median']:.4f}，q95 {stats['statistic_a']['q95']:.4f}（資訊欄）")
    print(f"  B = |mean(後 5) − mean(前 5)|/mean：中位數 {stats['statistic_b']['median']:.4f}，q95 {stats['statistic_b']['q95']:.4f}（資訊欄）")
    print(f"  G-F(iii) 的門檻固定為 B ≤ {FD_DRIFT_BASE_THRESHOLD}；null 是抽樣雜訊的上界，不定門檻（探針的 z 跨 epoch 固定）")
    payload = {
        "kind": "probe_null",
        **stats,
        "reference": {"split": "test", "n": int(len(test_split)), "note": "與訓練時的 FDProbe 相同：judge 特徵、真實測試集全體"},
        "pool": {"split": "train", "n": int(len(train_split))},
        "probe_fd_floor": stats["fd_mean"],
        "fd_floor_2000_vs_2000": floor_2000,
        "threshold_b": FD_DRIFT_BASE_THRESHOLD,
        "null_role": "upper_bound",
        "null_role_note": "null 每個假 epoch 獨立重抽；實際探針的 z 與標籤跨 epoch 固定、沒有這項抽樣雜訊，所以 null 只是上界，不定門檻",
        "seed_key": seed_key,
        "seed": derive_seed(seed_key),
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "probe_null.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'probe_null.json'}")
    return 0


BLUR_SIGMAS = (0.5, 1.0, 1.5, 2.0)
BLUR_SPLIT_KEY = "reference|blur|split"
BINARISE_SHIFT_KEY = "reference|binarize|test"


def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """[-1, 1] 的影像在 [0, 1] 上做高斯模糊（半徑 ⌈3σ⌉、邊界補 0，也就是背景色），再回到 [-1, 1]；σ = 0 原樣回傳。

    每個通道各自模糊（`groups` = 通道數）：CIFAR-10 的三個顏色通道不能被同一個核混在一起（Phase 11）。
    """
    if sigma <= 0:
        return images
    radius = int(math.ceil(3.0 * sigma))
    t = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    weights = torch.exp(-t.pow(2) / (2.0 * sigma * sigma))
    weights = weights / weights.sum()
    channels = images.shape[1]
    kernel = (weights[:, None] * weights[None, :])[None, None].expand(channels, 1, -1, -1).contiguous()
    unit = (images + 1.0) * 0.5
    blurred = torch.nn.functional.conv2d(
        torch.nn.functional.pad(unit, (radius, radius, radius, radius)), kernel, groups=channels
    )
    return blurred * 2.0 - 1.0


@torch.no_grad()
def blur_rows(space, test_split, cfg, *, classifier: bool) -> tuple[list[dict], int]:
    """`blur_shift.json` 的每一列在一個特徵空間裡的版本：σ = 0 與 `BLUR_SIGMAS`，回傳 (列, 參考半的張數)。

    測試集以種子鍵 `reference|blur|split` 分兩半，前一半原樣當參考，後一半做高斯模糊。`build_blur` 用它算協定 judge，
    `build_robust_spaces` 用它算其他四個空間；只有分類器空間記準確率，像素比例與空間無關，每個空間都記。
    """
    from genlab.data import from_uint8, to_uint8
    from genlab.nn.classifier import accuracy, predict

    order = torch.randperm(len(test_split), generator=torch.Generator().manual_seed(derive_seed(BLUR_SPLIT_KEY))).to(test_split.images.device)
    half = len(test_split) // 2
    reference_images, reference_labels = test_split.images[order[:half]], test_split.labels[order[:half]]
    images_to_blur, labels_to_blur = test_split.images[order[half:]], test_split.labels[order[half:]]
    reference_features = embed(space, reference_images)
    mu_reference, sigma_reference = feature_stats(reference_features, ridge=cfg.fd_ridge)
    rows = []
    for sigma in (0.0, *BLUR_SIGMAS):
        images = from_uint8(to_uint8(gaussian_blur(images_to_blur, sigma)))
        features = embed(space, images)
        mu, cov = feature_stats(features, ridge=cfg.fd_ridge)
        unit = (images + 1.0) * 0.5
        row = {
            "sigma": sigma,
            "fd": frechet_distance(mu_reference, sigma_reference, mu, cov),
            "prdc": prdc_per_class(features, labels_to_blur, reference_features, reference_labels, k=cfg.prdc_k),
        }
        if classifier:
            row["judge_accuracy"] = accuracy(predict(space, images), labels_to_blur)
        row["full_ink_fraction"] = float((unit >= 254.5 / 255.0).float().mean())
        row["mid_tone_fraction"] = float(((unit > 0.1) & (unit < 0.9)).float().mean())
        rows.append(row)
    return rows, int(half)


def build_blur(profile, device: torch.device) -> int:
    """`results/reference/blur_shift.json`：模糊的真實影像在 judge 空間的 FD、PRDC 與 judge 準確率（CHANGELOG 2026-09-14-27）。

    測試集以固定種子分兩半：一半原樣當參考，另一半做 σ ∈ {0.5, 1, 1.5, 2} 像素的高斯模糊，σ = 0 是同規模的
    real-vs-real 基準。它回答讀表時的一個問題：judge 空間的 density 與 precision 對模糊怎麼反應——
    VAE 的樣本偏模糊，它的 density 要對著這幾列讀，不能直接當成家族之間的品質排序。
    """
    start = utc_timestamp()
    cfg = profile.evaluation
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
    rows, half = blur_rows(judge, test_split, cfg, classifier=True)
    for row in rows:
        p = row["prdc"]
        print(f"σ = {row['sigma']:.1f}：FD {row['fd']:.2f}，precision {p['precision']:.3f}，recall {p['recall']:.3f}，"
              f"density {p['density']:.3f}，coverage {p['coverage']:.3f}，judge {row['judge_accuracy']:.4f}，"
              f"中間調 {row['mid_tone_fraction']:.4f}")
    payload = {
        "kind": "blur_shift",
        "n_reference": int(half),
        "n_blurred": int(len(test_split) - half),
        "split_seed_key": BLUR_SPLIT_KEY,
        "split_seed": derive_seed(BLUR_SPLIT_KEY),
        "kernel": "Gaussian, radius ceil(3 sigma), zero padding on [0, 1], uint8 round trip before the judge",
        "rows": rows,
        "metadata": metadata_block(start_timestamp=start, config=profile),
    }
    if profile.smoke:
        print("\nsmoke 模式：不寫入 JSON")
        return 0
    write_json(REFERENCE_DIR / "blur_shift.json", payload, overwrite=True)
    print(f"已寫入 {REFERENCE_DIR / 'blur_shift.json'}")
    return 0


ROBUST_TRAINING_KEYS = ("test_accuracy", "train_accuracy", "train_seconds", "params", "epochs", "final_loss")
ROBUST_ENCODER_KEYS = ("train_seed", "params", "epochs", "final_loss", "ae_train_seconds", "scale_factor", "test_mse_per_image", "test_psnr_db")


def protocol_reference_agreement(payload: dict) -> dict:
    """協定 judge 的三組參考列對 `results/reference/` 原檔的最大絕對差：抽出來的函式沒有改變任何數字時全是 0。"""
    out: dict = {}
    ceiling = REFERENCE_DIR / "real_ceiling.json"
    if ceiling.exists():
        old = read_json(ceiling)["real_vs_real"]
        out["real_vs_real_fd"] = abs(old["fd"] - payload["real_vs_real"]["fd"])
        out["real_vs_real_density"] = abs(old["prdc"]["density"] - payload["real_vs_real"]["prdc"]["density"])
    blur = REFERENCE_DIR / "blur_shift.json"
    if blur.exists():
        pairs = list(zip(read_json(blur)["rows"], payload["blur"]["rows"]))
        out["blur_fd"] = max(abs(a["fd"] - b["fd"]) for a, b in pairs)
        out["blur_density"] = max(abs(a["prdc"]["density"] - b["prdc"]["density"]) for a, b in pairs)
    shift = REFERENCE_DIR / "binarise_shift.json"
    if shift.exists():
        old = read_json(shift)
        out["binarise_fd"] = abs(old["fd"] - payload["binarise_shift"]["fd"])
        out["binarise_density"] = abs(old["prdc"]["density"] - payload["binarise_shift"]["prdc"]["density"])
    return out


def build_robust_spaces(profile, device: torch.device) -> int:
    """Phase 9（§4.7 第 6 項）：兩個穩健性 judge、像素 PCA，以及五個特徵空間各自的參考列。

    judge 與 PCA 已經存在就沿用、不重訓：`results/robustness/` 的紀錄綁在那一份 checkpoint 上（紀錄帶著它的 SHA-256），
    重訓會讓既有紀錄與空間對不上。參考列每次都重算並覆寫：它們由 checkpoint 決定，重算得到同一組數字。
    `ae_s1` 由 `train_ae.py --train-seed 1` 訓練，這裡只檢查它在不在。協定 judge 的參考列另與 `results/reference/`
    的原檔比對（`protocol_agreement`），那是抽出來的 `blur_rows` 與 `binarise_shift_row` 沒有改變任何數字的證據。
    """
    start = utc_timestamp()
    cfg = profile.evaluation
    judge_cfg = profile.judge

    for name in ("judge_s1", "judge_f64"):
        path = feature_spaces.checkpoint_path(name)
        if path.exists():
            print(f"沿用既有的 {path}：穩健性紀錄綁在它上面，不重訓")
            continue
        seed = feature_spaces.judge_seed(name, profile)
        config = feature_spaces.classifier_config(name, profile)
        print(f"\n=== 訓練 {name}（種子 {seed}，feature_dim {config.feature_dim}）===")
        model, record = train_judge_network(profile, device, seed=seed, classifier_config=config)
        if profile.smoke:
            print("smoke 模式：不寫入 checkpoint")
            continue
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": config, "seed": seed, "record": record}, path)
        print(f"已寫入 {path}")
        if judge_cfg.enforce_min_accuracy and record["test_accuracy"] < judge_cfg.min_test_accuracy:
            print(f"\nFAIL: {name} 的測試準確率 {record['test_accuracy']:.4f} 低於 judge 的門檻 {judge_cfg.min_test_accuracy}")
            return 1

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    pca_path = feature_spaces.checkpoint_path("pixel_pca")
    if pca_path.exists():
        print(f"沿用既有的 {pca_path}")
    else:
        fitted = feature_spaces.fit_pixel_pca(train_split.images, feature_spaces.PIXEL_PCA_COMPONENTS)
        print(f"像素 PCA：前 {fitted['n_components']} 個主成分解釋 {fitted['explained_variance_ratio']:.4f} 的變異")
        if not profile.smoke:
            torch.save({key: value.cpu() if torch.is_tensor(value) else value for key, value in fitted.items()}, pca_path)
            print(f"已寫入 {pca_path}")

    missing = [name for name in feature_spaces.ROBUST_SPACES if not feature_spaces.checkpoint_path(name).exists()]
    if missing:
        print(f"\n缺少 {', '.join(missing)} 的 checkpoint（ae_s1 要先跑 scripts/train_ae.py --train-seed 1），不算參考列")
        return 0 if profile.smoke else 1

    subset = per_class_subset(train_split, cfg.images_per_class, seed=real_ceiling_subset_seed(0))
    print("\n=== 各空間的參考列 ===")
    for name in feature_spaces.ROBUST_SPACES:
        spec = feature_spaces.space_spec(name)
        path = feature_spaces.checkpoint_path(name)
        space = feature_spaces.load_space(name, profile, device)
        with torch.no_grad():
            subset_features = embed(space, subset.images)
            test_features = embed(space, test_split.images)
        mu_test, sigma_test = feature_stats(test_features, ridge=cfg.fd_ridge)
        mu_subset, sigma_subset = feature_stats(subset_features, ridge=cfg.fd_ridge)
        rows, half = blur_rows(space, test_split, cfg, classifier=spec.is_classifier)
        payload = {
            "kind": "robust_space_reference",
            "space": name,
            "space_kind": spec.kind,
            "feature_dim": int(test_features.shape[1]),
            "checkpoint": str(path),
            "checkpoint_sha256": feature_spaces.file_sha256(path),
            "real_vs_real": {
                "n_per_side": int(subset.images.shape[0]),
                "fd": frechet_distance(mu_test, sigma_test, mu_subset, sigma_subset),
                "prdc": prdc_per_class(subset_features, subset.labels, test_features, test_split.labels, k=cfg.prdc_k),
            },
            "blur": {"split_seed_key": BLUR_SPLIT_KEY, "n_reference": half, "rows": rows},
            "binarise_shift": binarise_shift_row(space, test_split, cfg, device, classifier=spec.is_classifier),
        }
        if spec.is_classifier:
            stored = torch.load(path, map_location="cpu", weights_only=False)
            payload["seed"] = stored.get("seed")
            payload["test_accuracy"] = evaluate_classifier(space, test_split)["accuracy"]
            record = stored.get("record")
            if record is None and name == feature_spaces.PROTOCOL_SPACE and (REFERENCE_DIR / "judge.json").exists():
                record = read_json(REFERENCE_DIR / "judge.json")
            payload["training"] = {key: record.get(key) for key in ROBUST_TRAINING_KEYS} if record else None
        elif spec.kind == "encoder":
            summary_path = TRAIN_RESULTS_DIR / f"{name}.json"
            summary = read_json(summary_path) if summary_path.exists() else None
            payload["training"] = {key: summary.get(key) for key in ROBUST_ENCODER_KEYS} if summary else None
        else:
            stored = torch.load(path, map_location="cpu", weights_only=False)
            payload["n_components"] = stored["n_components"]
            payload["explained_variance_ratio"] = stored["explained_variance_ratio"]
        if name == feature_spaces.PROTOCOL_SPACE:
            payload["protocol_agreement"] = protocol_reference_agreement(payload)
            print(f"協定 judge 對 results/reference/ 的最大絕對差：{payload['protocol_agreement']}")
        payload["metadata"] = metadata_block(start_timestamp=start, config=profile, checkpoint=str(path))

        rvr = payload["real_vs_real"]
        print(
            f"{name:10s} {payload['feature_dim']:3d} 維　real-vs-real FD {rvr['fd']:.4g}、density {rvr['prdc']['density']:.3f}、"
            f"coverage {rvr['prdc']['coverage']:.3f}　σ = 0／0.5 的 density {rows[0]['prdc']['density']:.3f}／{rows[1]['prdc']['density']:.3f}"
            f"　二值化 FD {payload['binarise_shift']['fd']:.4g}"
        )
        if not profile.smoke:
            write_json(ROBUSTNESS_REFERENCE_DIR / f"{name}.json", payload, overwrite=True)
    if not profile.smoke:
        print(f"\n已寫入 {ROBUSTNESS_REFERENCE_DIR}/*.json")
    return 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生參考數值")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--ceiling", action="store_true")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--floors", action="store_true")
    parser.add_argument("--binarise", action="store_true", help="E 家族的兩個參考數字（二值化的域偏移地板與 TSTR 天花板）")
    parser.add_argument("--probe-null", action="store_true", help="GAN 探針的 null 分布（探針的地板與抽樣雜訊的上界）")
    parser.add_argument("--blur", action="store_true", help="模糊的真實影像在 judge 空間的 FD、PRDC 與 judge 準確率（讀 density 用）")
    parser.add_argument(
        "--robust-spaces", action="store_true",
        help="Phase 9：兩個穩健性 judge、像素 PCA 與五個特徵空間的參考列（不在 --all 裡；要先有 ae_s1.pt）",
    )
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not (args.judge or args.ceiling or args.sanity or args.floors or args.binarise or args.probe_null or args.blur
            or args.robust_spaces or args.all):
        parser.error("至少要指定 --judge、--ceiling、--sanity、--floors、--binarise、--probe-null、--blur、--robust-spaces 或 --all 其中之一")

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")
    print()

    # 逐旗標分派。judge 固定排第一：ceiling 與 sanity 都要載入它的權重，所以 --all 必須先把它訓練出來。
    # --all 的完整順序是 judge → ceiling → floors → sanity → binarise → probe_null → blur（--robust-spaces 不在 --all 裡）。
    # 任何一步非零就停下並回傳該碼。
    steps = []
    if args.judge or args.all:
        steps.append(("judge", build_judge))
    if args.ceiling or args.all:
        steps.append(("ceiling", build_ceiling))
    if args.floors or args.all:
        steps.append(("floors", build_floors))
    if args.sanity or args.all:
        steps.append(("sanity", build_sanity))
    if args.binarise or args.all:
        steps.append(("binarise", build_binarise))
    if args.probe_null or args.all:
        steps.append(("probe_null", build_probe_null))
    if args.blur or args.all:
        steps.append(("blur", build_blur))
    if args.robust_spaces:
        steps.append(("robust_spaces", build_robust_spaces))

    for name, build in steps:
        print(f"\n=== {name} ===")
        code = build(profile, device)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
