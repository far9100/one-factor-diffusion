# 訓練設定 F 的 SN-GAN 與診斷 F0 的 2014 年 MLP GAN（plan.md §4.4、§4.5、§5 Phase 8 任務 3 與 4）。
"""兩代 GAN 與它們的消融變體共用這一支腳本；差別全在 `GANConfig`（`Profile.gan` 與 `Profile.gan2014`）。

迴圈是 `training_gan.train_gan`（§4.5）：預算 18,720 次 G 更新、一個 epoch 468 次、n_dis 次 D 步配一次 G 步、
G-EMA、每個 epoch 一次 FD 探針（judge 的特徵空間、2,000 張、固定的 z），結束前重算 EMA 生成器的
standing statistics。checkpoint 的 `ema` 是 G-EMA（F0 沒有 EMA 時就是最終權重），所以 `evaluate.py`
與 `figures.py` 讀 GAN 的方式與讀其他網路完全相同。

探針需要 `checkpoints/judge.pt`；冒煙模式略過探針（`fd_curve` 為 null）。閘門 G-F（§5）看的是格位的
TRTS、逐類 coverage 與 `fd_curve` 最後 10 個 epoch 的漂移量 B = |mean(後 5) − mean(前 5)|/mean，門檻
max(0.10, 1.5 × q95_B)，q95_B 來自 `results/reference/probe_null.json`（`reference.py --probe-null`）；
前兩項要等格位評估之後才有，所以這支只印出第三項與它的判定，原統計量 A = (max − min)/mean 一起印、
只作資訊欄。`--gate` 不訓練，只用既有摘要裡的 `fd_curve` 重算第三項並寫回摘要（2026-09-14 改定門檻
時補算先前訓練的網路用的就是它）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.baselines.gan import FD_STABILITY_WINDOW, fd_stability_statistics
from genlab.config import get_profile
from genlab.data import from_uint8, load_split, per_class_subset, to_uint8
from genlab.eval.classifier_metrics import load_judge
from genlab.matrix import VARIANTS, base_model, known_models
from genlab.training import CHECKPOINT_DIR, SAMPLES_DIR
from genlab.training_gan import FDProbe, sample_z, to_pixels, train_gan
from genlab.utils import (
    REFERENCE_DIR,
    derive_seed,
    metadata_block,
    read_json,
    save_image_grid,
    setup_runtime,
    utc_timestamp,
    write_json,
)

# 這支能訓練的名字：兩個 GAN 基底模型與它們有訓練的變體（登錄表說家族是 gan 的都算）。
GAN_MODELS = tuple(
    name for name in known_models()
    if registry.spec(name).family == "gan" and (name not in VARIANTS or VARIANTS[name].trained)
)


def gan_config(model_name: str, profile):  # noqa: ANN001
    """F0 走 `profile.gan2014`，其餘走 `profile.gan`（與 `registry.LoadedModel.gan_config` 同一條規則）。"""
    return profile.gan2014 if base_model(model_name) == "cgan_mlp2014_pixel" else profile.gan


def probe_references(reference_dir: Path = REFERENCE_DIR) -> tuple[dict | None, float | None]:
    """G-F(iii) 的兩個參考：`probe_null.json`（null 分布與門檻；沒有就是 None）與 2,000 對 2,000 的 FD 地板。

    地板先從 `probe_null.json` 讀（它抄了一份），沒有再退到 `metric_sanity.json` 的 `fd_floor["2000"]`。
    """
    null_path = reference_dir / "probe_null.json"
    null = read_json(null_path) if null_path.exists() else None
    floor = null.get("fd_floor_2000_vs_2000") if null is not None else None
    if floor is None:
        sanity_path = reference_dir / "metric_sanity.json"
        if sanity_path.exists():
            floor = ((read_json(sanity_path).get("fd_floor") or {}).get("2000") or {}).get("mean")
    return null, floor


def fd_stability(fd_curve: list[float] | None, null: dict | None = None) -> dict | None:
    """`baselines.gan.fd_stability_statistics` 的別名：判定用 B（漂移量），A 只作資訊欄。"""
    return fd_stability_statistics(fd_curve, null)


def probe_fields(fd_curve: list[float] | None, cfg, *, null: dict | None, floor: float | None) -> dict:  # noqa: ANN001
    """寫進訓練摘要的四個探針欄位（§4.5）：`fd_stability`、`probe_fd_floor`、`probe_fd_last10_mean`、`probe_uses_ema`。

    `probe_uses_ema`：探針一律吃 `ema.shadow`；F 的 EMA 是 0.999，F0 的 `ema_decay = 0` 讓 shadow 每步等於
    現行權重，所以 F0 記 False——欄位說的是探針量到的是不是平均過的生成器。
    """
    stability = fd_stability(fd_curve, null)
    last = [float(v) for v in fd_curve[-FD_STABILITY_WINDOW:]] if fd_curve else []
    return {
        "fd_stability": stability,
        "probe_fd_floor": floor,
        "probe_fd_last10_mean": (sum(last) / len(last)) if len(last) == FD_STABILITY_WINDOW else None,
        "probe_uses_ema": bool(cfg.ema_decay > 0),
    }


def print_stability(fields: dict) -> None:
    """G-F(iii) 的三行：視窗均值對地板、判定用的 B 與門檻、資訊欄的 A。"""
    stability = fields["fd_stability"]
    if stability is None:
        print(f"G-F(iii)     : fd_curve 不足 {FD_STABILITY_WINDOW} 個 epoch，不判定")
        return
    floor = fields["probe_fd_floor"]
    floor_text = f"{floor:.2f}" if floor is not None else "未知"
    q95_b = stability["null_q95_b"]
    q95_a = stability["null_q95_a"]
    null_text = f"q95_B {q95_b:.4f}" if q95_b is not None else "沒有 probe_null.json，門檻退到 0.10"
    verdict = "通過" if stability["passed"] else "未通過"
    print(
        f"G-F(iii)     : 最後 {stability['window']} 個 epoch 的探針 FD 均值 {stability['mean']:.3f}"
        f"（2,000 對 2,000 的地板 {floor_text}；探針 2,000 對 10,000，不與格位比較）"
    )
    print(
        f"               B = |mean(後半) − mean(前半)|/mean = {stability['drift_b']:.4f}，"
        f"門檻 max({stability['base_threshold_b']}, {stability['null_factor']} × q95_B) = {stability['threshold_b']:.4f}"
        f"（{null_text}）：{verdict}"
    )
    print(
        f"               A = (max − min)/mean = {stability['ratio_a']:.4f}"
        + (f"（null 的 q95 {q95_a:.4f}）" if q95_a is not None else "")
        + "：資訊欄，不判定"
    )


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練設定 F 的 SN-GAN 或診斷 F0 的 2014 MLP GAN")
    parser.add_argument("--model", required=True, choices=list(GAN_MODELS))
    parser.add_argument("--train-seed", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gate", action="store_true", help="只用既有摘要的 fd_curve 重算閘門 G-F(iii) 的統計量並寫回，不訓練")
    args = parser.parse_args()

    start = utc_timestamp()
    profile = registry.config_for(args.model, get_profile(args.smoke))
    cfg = gan_config(args.model, profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"smoke_{args.model}" if args.smoke else args.model
    summary_path = registry.train_summary_path(args.model, args.train_seed)

    if args.gate:
        # 同一條 fd_curve 的重新判定寫回既有的摘要（摘要本來就是可覆寫的紀錄）。
        print("=== 閘門 G-F(iii) ===")
        print(f"argv        : {' '.join(sys.argv)}")
        print(f"model       : {args.model}，train_seed {args.train_seed}")
        if args.smoke or summary_path is None or not summary_path.exists():
            print(f"沒有摘要可以重算：{summary_path}")
            return 1
        summary = read_json(summary_path)
        null, floor = probe_references()
        fields = probe_fields(summary.get("fd_curve"), cfg, null=null, floor=floor)
        print_stability(fields)
        summary.update(fields)
        write_json(summary_path, summary, overwrite=True)
        print(f"已把 G-F(iii) 的統計量寫回 {summary_path}")
        stability = fields["fd_stability"]
        return 0 if stability is None or stability["passed"] else 1

    print("=== 設定 ===")
    print(f"argv        : {' '.join(sys.argv)}")
    print(f"model       : {args.model}" + (f"（{base_model(args.model)} 的變體：{dict(VARIANTS[args.model].overrides)}）" if args.model in VARIANTS else ""))
    print(f"train_seed  : {args.train_seed}")
    print(f"profile     : {profile.name}")
    print(f"device      : {device}")
    print(f"architecture: {cfg.architecture}，z {cfg.z_dim} ~ {cfg.z_distribution}，conditioning {cfg.conditioning}，spectral_norm {cfg.spectral_norm}")
    if cfg.architecture == "dcgan":
        print(f"channels    : G {cfg.generator_channels}，D {cfg.discriminator_channels}，init_std {cfg.init_std}")
    else:
        print(f"mlp         : G {cfg.mlp_hidden_z}/{cfg.mlp_hidden_y}/{cfg.mlp_hidden_joint}，D maxout {cfg.maxout_x}/{cfg.maxout_y}/{cfg.maxout_joint}，dropout {cfg.dropout}")
    print(f"loss        : {cfg.loss}，r1_gamma {cfg.r1_gamma}，orthogonal_beta {cfg.orthogonal_beta}")
    print(f"optimizer   : {cfg.optimizer} lr {cfg.lr} betas {cfg.betas} lr_decay {cfg.lr_decay} momentum {cfg.momentum_start}→{cfg.momentum_end}")
    print(f"budget      : {cfg.budget_updates} 次 G 更新，{cfg.epochs} epochs（每個 {cfg.budget_updates // cfg.epochs}），n_dis {cfg.n_dis}，batch {cfg.batch_size}")
    print(f"ema         : {cfg.ema_decay}，standing_stats_batches {cfg.standing_stats_batches}，fd_probe_samples {cfg.fd_probe_samples}")

    split = load_split("train", device=device)
    if profile.train.train_images is not None:
        split = per_class_subset(split, profile.train.train_images // 10, seed=args.train_seed)
    print(f"train set   : {len(split)} 張，各類 {split.class_counts()}")

    # FD 探針（§4.5）：冒煙略過——冒煙的 judge 門檻是關的，而且 4 步的曲線沒有意義。
    probe = None
    if not args.smoke:
        judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)
        probe = FDProbe(
            judge, load_split("test", device=device), cfg,
            model_name=args.model, train_seed=args.train_seed, device=device, ridge=profile.evaluation.fd_ridge,
        )
        print(f"fd probe    : {probe.labels.shape[0]} 張，種子鍵 {probe.seed_key}")

    # V9 的訓練途中快照：固定一批 z（`figure|V9`），每個快照 epoch 用 EMA 生成器（eval 模式）生成。
    snapshot_dir = SAMPLES_DIR / f"{run_name}_s{args.train_seed}"
    snapshot_labels = torch.arange(10, device=device).repeat_interleave(4)
    snapshot_z = sample_z(
        snapshot_labels.shape[0], cfg, torch.Generator(device=device).manual_seed(derive_seed("figure|V9")), device
    )

    @torch.no_grad()
    def snapshot_fn(ema_model, epoch: int) -> None:  # noqa: ANN001
        ema_model.eval()
        images = from_uint8(to_uint8(to_pixels(ema_model(snapshot_z, snapshot_labels), ema_model)))
        save_image_grid(images, snapshot_dir / f"epoch_{epoch}.png", nrow=4)

    print("\n=== 訓練 ===")
    summary = train_gan(
        config=cfg,
        model_name=run_name,
        train_seed=args.train_seed,
        split=split,
        device=device,
        resume=args.resume,
        log_path=summary_path.parent / f"{run_name}_s{args.train_seed}.csv",
        snapshot_epochs=profile.figures.snapshot_epochs,
        snapshot_fn=snapshot_fn,
        probe=probe,
    )
    null, floor = probe_references()
    fields = probe_fields(summary["fd_curve"], cfg, null=null, floor=floor)

    print("\n=== 結果 ===")
    print(f"params G     : {summary['params']:,}")
    print(f"params D     : {summary['params_discriminator']:,}")
    print(f"steps        : {summary['steps']} (預期 {summary['expected_steps']})，資料走了 {summary['data_passes']} 輪")
    print(f"last epoch   : loss_g {summary['last_epoch_mean_loss']:.4f}，loss_d {summary['last_epoch_mean_loss_d']:.4f}")
    print(f"final lr     : {summary['final_lr']:.6g}" + (f"，momentum {summary['final_momentum']:.4f}" if summary["final_momentum"] is not None else ""))
    print(f"total seconds: {summary['total_seconds']:.1f}（不含探針與快照）")
    if summary["peak_vram_bytes"] is not None:
        print(f"peak vram    : {summary['peak_vram_bytes'] / 2**30:.2f} GiB")
    if summary["fd_curve"]:
        print(f"fd probe     : 第 1 個 epoch {summary['fd_curve'][0]:.2f} → 最後 {summary['fd_curve'][-1]:.2f}（2,000 對 10,000，不與格位比較）")
        print_stability(fields)
    print(f"standing     : {summary['standing_stats']}")
    print(f"snapshots    : epochs {list(summary['snapshot_epochs'])} → {snapshot_dir}")
    print(f"checkpoint   : {summary['checkpoint']}")

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    payload = {
        "model": args.model,
        "train_seed": args.train_seed,
        **summary,
        "architecture": cfg.architecture,
        "loss": cfg.loss,
        "optimizer": cfg.optimizer,
        **fields,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": args.train_seed},
            checkpoint=summary["checkpoint"],
        ),
    }
    write_json(summary_path, payload, overwrite=True)
    print(f"已寫入 {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
