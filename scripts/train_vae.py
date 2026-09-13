# 訓練設定 E 的類別條件 VAE，並算它的閘門統計量與測試集似然（plan.md §4.4、§4.5、§5 Phase 8 任務 2）。
"""設定 E 與它的消融變體共用這一支腳本。

訓練走 `training.train()`（§4.5）：同一個預算（batch 128、40 個 epoch、18,720 步）、同一套種子規則，
只換三件事——損失是每張影像的 −ELBO、學習率 1e-3、不裁梯度也不用 EMA（`Profile.vae_train`）。
`ema_decay = 0` 讓 checkpoint 的 `ema` 就是最終權重，所以 `evaluate.py`、`figures.py` 讀 VAE 的方式
與讀擴散網路完全相同。變體（`cvae_cb_pixel_dz2` 等）由登錄表把覆寫套進 profile，
checkpoint 與訓練摘要各用自己的名字；摘要寫到 `results/phase8/ablation/train/`。

訓練完立刻算閘門 G-E(ii) 的兩個統計量（§5 Phase 8）：judge 讀後驗均值重建的測試影像的準確率，
與 active units（Var_x[μ_j] > 0.01 的潛碼維度數，Burda et al. 2016 §5.2）。兩者都寫進摘要；
只有主模型 `cvae_cb_pixel` 以它們決定回傳碼，變體只記錄（d_z = 2 的變體不可能有 8 個 active units，
那不是失敗，是它的設計）。

`--likelihood` 對已訓練的 checkpoint 算測試集的 ELBO 與 IWAE-k（§4.8 的 `vae_likelihood`），
寫到 `results/phase8/vae_likelihood/{model}_s{seed}.json`（不覆寫）。IWAE-1000 含十個類別的邊際化
是 10⁸ 次解碼器前向，主設定每個模型約十分鐘；開發時用 `--iwae-k 100`。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.baselines.samplers import unit_to_signed
from genlab.baselines.vae import (
    active_units,
    likelihood_report,
    negative_elbo_loss_fn,
    posterior_mean_variances,
    prepare_inputs,
)
from genlab.config import get_profile
from genlab.data import from_uint8, load_split, per_class_subset, to_uint8
from genlab.eval.classifier_metrics import load_judge
from genlab.eval.efficiency import parameter_count
from genlab.matrix import VARIANTS, base_model, main_knob_value
from genlab.nn.classifier import accuracy, predict
from genlab.training import CHECKPOINT_DIR, SAMPLES_DIR, train
from genlab.utils import (
    VAE_LIKELIHOOD_DIR,
    derive_seed,
    metadata_block,
    save_image_grid,
    setup_runtime,
    utc_timestamp,
    write_json,
)

# 這支能訓練的名字：主模型加上它有訓練的變體（`gmm30` 不訓練，借用主模型的 checkpoint）。
VAE_MODELS = ("cvae_cb_pixel",) + tuple(
    name for name, variant in VARIANTS.items() if variant.base == "cvae_cb_pixel" and variant.trained
)

# 閘門 G-E(ii) 的門檻（§5 Phase 8；protocol constant，只有作者能改）。
GATE_JUDGE_ACCURACY = 0.99
GATE_ACTIVE_UNITS = 8
ACTIVE_UNIT_THRESHOLD = 0.01


@torch.no_grad()
def reconstruct_from_posterior_means(model, images, labels, *, batch_size: int = 512):  # noqa: ANN001
    """encode → μ → decode，回 [-1, 1] 的影像。閘門用均值而不是後驗樣本：量的是「z 還留著什麼」。"""
    out = []
    for start in range(0, images.shape[0], batch_size):
        chunk_labels = labels[start : start + batch_size]
        mu, _ = model.encode(images[start : start + batch_size], chunk_labels)
        out.append(unit_to_signed(model.decode(mu, chunk_labels)))
    return torch.cat(out)


@torch.no_grad()
def gate_statistics(model, profile, device, *, model_name: str) -> dict:  # noqa: ANN001
    """G-E(ii) 的兩個統計量（§5 Phase 8）。

    第一條問「重建後的影像 judge 還讀得出類別嗎」；第二條問「潛碼有沒有在用」——
    M2 的標籤直接進解碼器，一個完全忽略 z 的解碼器也能重建出 judge 讀得對的數字，
    只看第一條會因為錯誤的理由通過。Bernoulli 變體的輸入先以固定種子二值化一次。
    """
    test = load_split("test", device=device)
    if profile.smoke:
        test = per_class_subset(test, 16, seed=0)
    generator = torch.Generator(device=device).manual_seed(derive_seed("gate|binarize"))
    encoder_input, _ = prepare_inputs(test.images, model.config.likelihood, generator)

    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
    rebuilt = reconstruct_from_posterior_means(model, encoder_input, test.labels)
    judge_accuracy = accuracy(predict(judge, rebuilt), test.labels)
    variances = posterior_mean_variances(model, encoder_input, test.labels)
    n_active = active_units(variances, ACTIVE_UNIT_THRESHOLD)
    enforced = base_model(model_name) == model_name
    return {
        "reconstruction_judge_accuracy": judge_accuracy,
        "active_units": n_active,
        "d_z": int(variances.shape[0]),
        "active_unit_threshold": ACTIVE_UNIT_THRESHOLD,
        "posterior_mean_variances": [float(v) for v in variances],
        "thresholds": {"judge_accuracy": GATE_JUDGE_ACCURACY, "active_units": GATE_ACTIVE_UNITS},
        "passed": bool(judge_accuracy >= GATE_JUDGE_ACCURACY and n_active >= GATE_ACTIVE_UNITS),
        "enforced": enforced,
        "n_images": len(test),
    }


def print_gate(stats: dict) -> None:
    print(
        f"judge 讀後驗均值重建: {stats['reconstruction_judge_accuracy']:.4f}"
        f"（門檻 {stats['thresholds']['judge_accuracy']}，{stats['n_images']} 張測試影像）"
    )
    print(
        f"active units          : {stats['active_units']}/{stats['d_z']}"
        f"（Var_x[μ_j] > {stats['active_unit_threshold']}；門檻 {stats['thresholds']['active_units']}）"
    )
    verdict = "通過" if stats["passed"] else "未通過"
    scope = "" if stats["enforced"] else "（變體：只記錄，不擋）"
    print(f"閘門 G-E(ii)：{verdict}{scope}")


def run_likelihood(model, args, profile, device, start: str) -> int:  # noqa: ANN001
    cfg = profile.likelihood
    k = args.iwae_k if args.iwae_k is not None else cfg.iwae_k
    test = load_split("test", device=device)
    if profile.smoke:
        test = per_class_subset(test, 16, seed=0)
    iwae_key = f"iwae|{args.model}|s{args.train_seed}"
    binarize_key = "iwae|binarize"
    generator = torch.Generator(device=device).manual_seed(derive_seed(iwae_key))
    binarise_generator = torch.Generator(device=device).manual_seed(derive_seed(binarize_key))

    print(f"\n=== 測試集似然（k = {k}，{len(test)} 張，分塊 {cfg.chunk_images} 張 × {cfg.chunk_samples} 個樣本）===")
    clock = time.perf_counter()
    report = likelihood_report(
        model, test.images, test.labels, k=k, generator=generator,
        chunk_images=cfg.chunk_images, chunk_samples=cfg.chunk_samples,
        binarise_generator=binarise_generator,
    )
    seconds = time.perf_counter() - clock
    print(f"資料          : {'動態二值化' if report['binarised'] else '[0, 1] 灰階'}（似然 {report['likelihood']}）")
    print(f"ELBO  真實標籤: {report['elbo_true_label']:.2f} nats    類別邊際: {report['elbo_class_marginal']:.2f} nats")
    print(f"IWAE  真實標籤: {report['iwae_true_label']:.2f} nats    類別邊際: {report['iwae_class_marginal']:.2f} nats")
    print(f"NLL   類別邊際: {report['nll_class_marginal']:.2f} nats（閘門 G-E(i) 看的是 Bernoulli 變體的這一個數）")
    print(f"秒數          : {seconds:.0f}")

    if args.smoke:
        print("\nsmoke 模式：不寫入似然 JSON")
        return 0
    out = VAE_LIKELIHOOD_DIR / f"{args.model}_s{args.train_seed}.json"
    payload = {
        "model": args.model,
        "train_seed": args.train_seed,
        **report,
        "seconds": seconds,
        "iwae_seed": derive_seed(iwae_key),
        "iwae_seed_key": iwae_key,
        "binarize_seed": derive_seed(binarize_key) if report["binarised"] else None,
        "binarize_seed_key": binarize_key if report["binarised"] else None,
        "metadata": metadata_block(
            start_timestamp=start, config=profile, seeds={"train": args.train_seed},
            checkpoint=str(registry.checkpoint_path(args.model, args.train_seed, args.smoke)),
        ),
    }
    write_json(out, payload, overwrite=False)
    print(f"已寫入 {out}")
    return 0


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練設定 E 的類別條件 VAE（或算它的似然／閘門）")
    parser.add_argument("--model", default="cvae_cb_pixel", choices=list(VAE_MODELS))
    parser.add_argument("--train-seed", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--likelihood", action="store_true", help="對已訓練的 checkpoint 算測試集 ELBO 與 IWAE，不訓練")
    parser.add_argument("--iwae-k", type=int, default=None, help="IWAE 的樣本數；預設取 profile（正式 1000，開發用 100）")
    parser.add_argument("--gate", action="store_true", help="只算閘門 G-E(ii) 的統計量，不訓練")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = utc_timestamp()
    base_profile = get_profile(args.smoke)
    profile = registry.config_for(args.model, base_profile)
    cfg = profile.vae
    train_cfg = profile.vae_train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"smoke_{args.model}" if args.smoke else args.model
    tau_main = main_knob_value("tau", profile.evaluation)

    print("=== 設定 ===")
    print(f"argv       : {' '.join(sys.argv)}")
    print(f"model      : {args.model}" + (f"（{base_model(args.model)} 的變體：{dict(VARIANTS[args.model].overrides)}）" if args.model in VARIANTS else ""))
    print(f"train_seed : {args.train_seed}")
    print(f"profile    : {profile.name}")
    print(f"device     : {device}")
    print(f"vae        : d_z {cfg.d_z}, enc {cfg.encoder_channels}, fc {cfg.fc_dim}, dec {cfg.decoder_channels}, likelihood {cfg.likelihood}, beta {cfg.beta}")
    print(f"budget     : {train_cfg.epochs} epochs, batch {train_cfg.batch_size}, lr {train_cfg.lr}, grad_clip {train_cfg.grad_clip}, ema {train_cfg.ema_decay}")

    if args.likelihood or args.gate:
        loaded = registry.load_trained(args.model, args.train_seed, profile, device, args.smoke)
        if args.gate:
            print("\n=== 閘門 G-E(ii) ===")
            stats = gate_statistics(loaded.network, profile, device, model_name=args.model)
            print_gate(stats)
            return 0 if stats["passed"] or not stats["enforced"] else 1
        return run_likelihood(loaded.network, args, profile, device, start)

    split = load_split("train", device=device)
    if train_cfg.train_images is not None:
        split = per_class_subset(split, train_cfg.train_images // 10, seed=args.train_seed)
    print(f"train set  : {len(split)} 張，各類 {split.class_counts()}")

    def model_factory() -> torch.nn.Module:
        # 與 train.py 相同：在 train() 內部播種之後才建構。
        return registry.build_network(args.model, profile)

    loss_fn = negative_elbo_loss_fn(cfg)

    # V9 的訓練途中快照：固定一批先驗噪音（`figure|V9`，與擴散網路同一個鍵），每個 epoch 用 τ_main 解碼。
    snapshot_dir = SAMPLES_DIR / f"{run_name}_s{args.train_seed}"
    snapshot_labels = torch.arange(10, device=device).repeat_interleave(4)
    snapshot_noise = torch.randn(
        (snapshot_labels.shape[0], cfg.d_z),
        generator=torch.Generator(device=device).manual_seed(derive_seed("figure|V9")),
        device=device,
    )

    @torch.no_grad()
    def snapshot_fn(ema_model, epoch: int) -> None:  # noqa: ANN001
        lam = ema_model.decode(tau_main * snapshot_noise, snapshot_labels)
        images = from_uint8(to_uint8(unit_to_signed(lam)))
        save_image_grid(images, snapshot_dir / f"epoch_{epoch}.png", nrow=4)

    summary_path = registry.train_summary_path(args.model, args.train_seed)
    print("\n=== 訓練 ===")
    summary = train(
        snapshot_epochs=profile.figures.snapshot_epochs,
        snapshot_fn=snapshot_fn,
        model_factory=model_factory,
        model_name=run_name,
        train_seed=args.train_seed,
        split=split,
        loss_fn=loss_fn,
        config=train_cfg,
        device=device,
        resume=args.resume,
        log_path=summary_path.parent / f"{run_name}_s{args.train_seed}.csv",
    )

    print("\n=== 結果 ===")
    print(f"parameters   : {summary['params']:,}")
    print(f"steps        : {summary['steps']} (預期 {summary['expected_steps']})")
    print(f"final -ELBO  : {summary['final_loss']:.3f} nats/張")
    print(f"last epoch   : {summary['last_epoch_mean_loss']:.3f} nats/張")
    print(f"total seconds: {summary['total_seconds']:.1f}（不含快照取樣）")
    if summary["peak_vram_bytes"] is not None:
        print(f"peak vram    : {summary['peak_vram_bytes'] / 2**30:.2f} GiB")
    print(f"snapshots    : epochs {list(summary['snapshot_epochs'])} → {snapshot_dir}")
    print(f"checkpoint   : {summary['checkpoint']}")

    print("\n=== 閘門 G-E(ii) ===")
    loaded = registry.load_trained(args.model, args.train_seed, profile, device, args.smoke)
    stats = gate_statistics(loaded.network, profile, device, model_name=args.model)
    print_gate(stats)

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    payload = {
        "model": args.model,
        "train_seed": args.train_seed,
        **summary,
        "params_encoder": parameter_count(loaded.network.encoder),
        "params_decoder": parameter_count(loaded.network.decoder),
        "likelihood": cfg.likelihood,
        "beta": cfg.beta,
        "d_z": cfg.d_z,
        "gate": stats,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": args.train_seed},
            checkpoint=summary["checkpoint"],
        ),
    }
    write_json(summary_path, payload, overwrite=True)
    print(f"已寫入 {summary_path}")
    if stats["enforced"] and not stats["passed"]:
        print("\n§5 Phase 8：閘門 G-E(ii) 未通過就停下來，把數字回報作者；d_z、β 與訓練配方都是 protocol constant。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
