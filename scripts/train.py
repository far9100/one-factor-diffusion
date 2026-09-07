# 訓練一個擴散網路（plan.md §4.5、§5 Phase 1 任務 4）。
"""四個模型共用這一支腳本。

Phase 1 只實作基準 `ddpm_unet_pixel`；`fm_unet_pixel`、`ddpm_unet_latent`、
`ddpm_dit_pixel` 分別在 Phase 4、3、5 接上，屆時只需要多一個目標函數或多一層包裝，
訓練迴圈本身不動。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile
from genlab.data import load_split, per_class_subset
from genlab.diffusion.ddpm import ddpm_loss
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import MODELS
from genlab.nn.unet import UNet
from genlab.training import TRAIN_RESULTS_DIR, train
from genlab.utils import metadata_block, setup_runtime, utc_timestamp, write_json


IMPLEMENTED = ("ddpm_unet_pixel",)


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練一個擴散網路")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--train-seed", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.model not in IMPLEMENTED:
        raise NotImplementedError(
            f"{args.model} 尚未實作；Phase 1 只有 {IMPLEMENTED}，"
            "其餘依 §5 分別在 Phase 3（潛空間）、Phase 4（Flow Matching）、Phase 5（DiT）接上"
        )

    start = utc_timestamp()
    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # smoke 的 checkpoint 必須與正式訓練分開：兩者的網路大小完全不同，
    # 而且 smoke 只跑幾步。共用檔名的話，一次隨手的 --smoke 就會覆寫掉
    # 一次跑了半小時的正式訓練，或讓 --resume 從一個小網路續跑。
    run_name = f"smoke_{args.model}" if args.smoke else args.model

    print("=== 設定 ===")
    print(f"argv       : {' '.join(sys.argv)}")
    print(f"model      : {args.model}")
    print(f"train_seed : {args.train_seed}")
    print(f"profile    : {profile.name}")
    print(f"device     : {device}")
    print(f"schedule   : T={profile.schedule.num_timesteps} β∈[{profile.schedule.beta_start:.3g}, {profile.schedule.beta_end:.3g}]")
    print(f"budget     : {profile.train.epochs} epochs, batch {profile.train.batch_size}, lr {profile.train.lr}")
    print(f"ema decay  : {profile.train.ema_decay}, p_uncond {profile.train.p_uncond}")

    split = load_split("train", device=device)
    if profile.train.train_images is not None:
        # smoke：取一個類別平衡的小子集，而不是前 N 筆——前 N 筆的類別分布是任意的。
        per_class = profile.train.train_images // 10
        split = per_class_subset(split, per_class, seed=args.train_seed)
    print(f"train set  : {len(split)} 張，各類 {split.class_counts()}")

    schedule = NoiseSchedule(profile.schedule, device=device)

    def model_factory() -> UNet:
        return UNet(profile.unet)

    p_uncond = profile.train.p_uncond
    # null token 的索引只看設定，不需要先建一個模型出來問它——
    # 模型必須在 train() 內部播種之後才建構，初始化才由訓練種子決定。
    null_index = profile.unet.num_classes

    def loss_fn(net, images, labels, generator):  # noqa: ANN001
        # 標籤丟棄用的是同一個 generator，所以它也由訓練種子決定（§2.3 第 3 條）。
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p_uncond
        dropped = torch.where(mask, torch.full_like(labels, null_index), labels)
        return ddpm_loss(net, images, dropped, schedule, generator)

    print("\n=== 訓練 ===")
    summary = train(
        model_factory=model_factory,
        model_name=run_name,
        train_seed=args.train_seed,
        split=split,
        loss_fn=loss_fn,
        config=profile.train,
        device=device,
        resume=args.resume,
        log_path=TRAIN_RESULTS_DIR / f"{run_name}_s{args.train_seed}.csv",
    )

    print("\n=== 結果 ===")
    print(f"parameters   : {summary['params']:,}")
    print(f"steps        : {summary['steps']} (預期 {summary['expected_steps']})")
    print(f"final loss   : {summary['final_loss']:.5f}")
    print(f"last epoch   : {summary['last_epoch_mean_loss']:.5f}")
    print(f"total seconds: {summary['total_seconds']:.1f}")
    print(f"checkpoint   : {summary['checkpoint']}")

    if args.smoke:
        print("\nsmoke 模式：不寫入結果 JSON")
        return 0

    payload = {
        "model": args.model,
        "train_seed": args.train_seed,
        **summary,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": args.train_seed},
            checkpoint=summary["checkpoint"],
        ),
    }
    out = TRAIN_RESULTS_DIR / f"{args.model}_s{args.train_seed}.json"
    write_json(out, payload, overwrite=True)
    print(f"已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
