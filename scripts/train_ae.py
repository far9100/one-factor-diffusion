# 訓練軸向 C 的自編碼器（plan.md §4.4、§4.5、§5 Phase 3 任務 1）。
"""第一階段：把影像壓成潛碼，並量出擴散階段要用的 `scale_factor`。

這支不共用 `training.train()`，因為兩者的配方**刻意不同**（§4.5）：自編碼器沒有 EMA、
用 Adam 而不是 AdamW、跑 30 個 epoch 而不是擴散的預算（MNIST 40 個，CIFAR-10 依執行目錄 48／96／192 個），而且損失的簽章也不一樣（它要 μ 與 log σ²，
不只要一個純量）。硬套同一個迴圈只會讓「這裡到底用了哪份配方」變成要讀兩個檔案才知道的事。
共用的是真正共用的部分：`iter_batches` 的批次順序與 `seed_everything` 的播種。

`scale_factor` 是這一階段真正的產出之一。擴散的雜訊排程假設目標大致是單位變異的，
而編碼器輸出的潛碼尺度是它自己學出來的、沒有理由剛好合適。所以訓練完之後量一次
潛碼的標準差，把 1/std 存進 checkpoint；擴散階段的目標是「後驗取樣 × scale_factor」，
取樣時再除回去才餵給解碼器（§4.4）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab.config import get_profile
from genlab.data import Split, iter_batches, load_split, per_class_subset
from genlab.eval.classifier_metrics import load_judge, tstr
from genlab.matrix import TRAIN_SEEDS, ae_scale_seed, real_ceiling_subset_seed, real_ceiling_tstr_seed
from genlab.eval.feature_metrics import feature_stats, frechet_distance
from genlab.nn.autoencoder import Autoencoder, ae_loss
from genlab.nn.classifier import accuracy, embed, predict
from genlab.training import CHECKPOINT_DIR
from genlab.utils import (
    REFERENCE_DIR,
    TRAIN_RESULTS_DIR,
    derive_seed,
    metadata_block,
    read_json,
    seed_everything,
    setup_runtime,
    utc_timestamp,
    write_json,
)



@torch.no_grad()
def measure_scale_factor(
    model: Autoencoder, split, *, seed: int, batch_size: int, device
) -> tuple[float, float]:
    """回傳 (scale_factor, 潛碼標準差)。

    用**後驗取樣**而不是均值來量（§4.4）：擴散實際要擬合的就是後驗樣本，
    而後驗樣本的變異必然大於均值的變異。拿均值量會把 scale_factor estimate 得太大，
    擴散的目標於是比它以為的更寬。
    """
    model.eval()
    generator = torch.Generator(device=device).manual_seed(int(seed))
    total = 0.0
    count = 0
    for images, _ in iter_batches(
        split, batch_size, generator=torch.Generator(device="cpu").manual_seed(int(seed)),
        shuffle=False, drop_last=False,
    ):
        mu, logvar = model.encode(images)
        z = Autoencoder.reparameterise(mu, logvar, generator)
        total += float(z.pow(2).sum())
        count += z.numel()
    # 潛碼的均值理論上接近 0（KL 把它拉向先驗），所以用二階原點矩當變異的估計。
    std = (total / count) ** 0.5
    return 1.0 / std, std


@torch.no_grad()
def reconstruction_metrics(model: Autoencoder, split, *, batch_size: int) -> dict:
    """測試集的重建品質：MSE、PSNR 與 KL。

    PSNR 在 [0, 1] 尺度上算（影像先由 [-1, 1] 映過去），這樣數字才與慣例可比——
    在 [-1, 1] 上直接算會因為峰值是 2 而整體高出 6.02 dB。
    """
    model.eval()
    mse_sum = kl_sum = 0.0
    count = 0
    # 每張影像的像素數（MNIST 784、CIFAR-10 3,072）：MSE 是對所有像素加總的，要除回每像素才有 PSNR。
    pixels = int(split.images[0].numel())
    for images, _ in iter_batches(
        split, batch_size, generator=torch.Generator(device="cpu").manual_seed(0),
        shuffle=False, drop_last=False,
    ):
        mu, logvar = model.encode(images)
        recon = model.decode(mu)  # 量重建品質用均值：後驗取樣的雜訊不是解碼器的錯
        _, parts = ae_loss(recon, images, mu, logvar, beta_kl=0.0)
        mse_sum += parts["mse"] * images.shape[0]
        kl_sum += float(((mu.pow(2) + logvar.exp() - 1.0 - logvar) * 0.5).flatten(1).sum(dim=1).sum())
        count += images.shape[0]

    mse_per_pixel_unit = (mse_sum / count) / pixels / 4.0  # [-1,1] 的平方誤差除以 4 → [0,1] 尺度
    import math

    return {
        "test_mse_per_image": mse_sum / count,
        "test_mse_per_pixel": (mse_sum / count) / pixels,
        "test_psnr_db": 10.0 * math.log10(1.0 / mse_per_pixel_unit),
        "test_kl_per_image": kl_sum / count,
    }


@torch.no_grad()
def reconstruct(model: Autoencoder, images, *, generator, batch_size: int = 512):
    """encode(sample=True) → decode，分批。

    §5 Phase 3 任務 2 指定用**後驗取樣**而不是均值：取樣時解碼器拿到的是擴散吐出來的
    碼，那是「像樣本的東西」而不是某張訓練影像的均值。閘門若用均值，量到的會是
    解碼器最順手的那條路徑，比實際使用的情形好一截。
    """
    out = []
    for start in range(0, images.shape[0], batch_size):
        chunk = images[start : start + batch_size]
        mu, logvar = model.encode(chunk)
        z = Autoencoder.reparameterise(mu, logvar, generator)
        out.append(model.decode(z))
    return torch.cat(out)


def run_gate(model: Autoencoder, profile, device, train_seed: int) -> tuple[int, dict | None]:
    """§5 Phase 3 任務 2 的重建閘門。

    兩個條件，門檻在設定裡（`AETrainConfig`）：重建後的真實影像拿去跑 TSTR，要落在真實天花板的門檻以內
    （MNIST 1.0 pp，CIFAR-10 主資料集 1.5 pp）；judge 讀重建後的測試影像，要落在它讀真實影像時的 0.5 pp 以內
    （主資料集這一項只記錄不擋；先導與 `cifar10_b2` 兩個目錄兩項都只記錄）。

    閘門的用途不是「自編碼器好不好」，而是**把軸向 C 的變因隔離乾淨**。潛空間擴散
    如果分數低，原因可能是擴散難做，也可能只是第一階段丟了太多資訊。閘門通過就代表
    後者被排除了：資訊還在，剩下的差距才能算到「換了操作空間」頭上。

    兩個門檻分別對應兩件事：TSTR 那條問「重建後的影像還教得會分類器嗎」，
    judge 那條問「重建後的影像還看得出是原本那個類別嗎」。前者對細節的損失敏感，
    後者對類別語意的損失敏感，缺一不可。
    """
    ceiling_path = REFERENCE_DIR / "real_ceiling.json"
    judge_path = REFERENCE_DIR / "judge.json"
    if not (ceiling_path.exists() and judge_path.exists()):
        print("缺少 real_ceiling.json 或 judge.json，請先跑 scripts/reference.py --judge --ceiling")
        return 1, None

    ceiling = read_json(ceiling_path)
    judge_reference = read_json(judge_path)["test_accuracy"]
    cfg = profile.evaluation

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    judge = load_judge(profile.classifier, CHECKPOINT_DIR / "judge.pt", device)

    generator = torch.Generator(device=device).manual_seed(derive_seed(f"ae_gate|s{train_seed}"))

    # 條件一：重建後的訓練子集拿去跑 TSTR，與真實天花板比。
    subset = per_class_subset(train_split, cfg.images_per_class, seed=real_ceiling_subset_seed(0))
    rebuilt = Split(images=reconstruct(model, subset.images, generator=generator), labels=subset.labels)
    gate_tstr = tstr(
        rebuilt, test_split,
        epochs=cfg.tstr_epochs, lr=cfg.tstr_lr, batch_size=cfg.tstr_batch_size,
        seed=real_ceiling_tstr_seed(0), device=device,
        cosine_decay=cfg.tstr_cosine_decay, config=profile.classifier,
    )["accuracy"]
    tstr_gap = (ceiling["accuracy_mean"] - gate_tstr) * 100

    # 條件二：judge 讀重建後的測試影像。
    rebuilt_test = reconstruct(model, test_split.images, generator=generator)
    judge_accuracy = accuracy(predict(judge, rebuilt_test), test_split.labels)
    judge_gap = (judge_reference - judge_accuracy) * 100

    # 重建影像對真實測試集的 FD（judge 空間，plan.md §4.9 Phase 12 第 4 點）：軸向 C 在 FD 上的資訊上限。
    # TSTR 與 judge 準確率量的是「類別還在不在」，FD 量的是「分布還在不在」；只有前兩個的話，
    # 潛空間那一列的 FD 差距有多少來自自編碼器、多少來自擴散，就拆不開。
    with torch.no_grad():
        reconstruction_fd = frechet_distance(
            *feature_stats(embed(judge, rebuilt_test), ridge=cfg.fd_ridge),
            *feature_stats(embed(judge, test_split.images), ridge=cfg.fd_ridge),
        )
    print(f"重建影像的 FD : {reconstruction_fd:.4f}（judge 空間，對真實測試集；real-vs-real 的地板見 metric_sanity）")

    # 門檻由 profile 給：MNIST 是 1.0／0.5，CIFAR-10 當主資料集時 TSTR 放寬到 1.5、
    # judge 那一項只記錄（§4.9 Phase 13 第 3 點：CIFAR-10 的 judge 只有約 0.82，那一項帶著 judge 自己的誤差）。
    ae_cfg = profile.ae_train
    tstr_ok = tstr_gap <= ae_cfg.gate_tstr_pp
    judge_ok = judge_gap <= ae_cfg.gate_judge_pp
    print(f"重建後的 TSTR   : {gate_tstr:.4f}   真實天花板 {ceiling['accuracy_mean']:.4f}   差 {tstr_gap:+.2f} pp（門檻 {ae_cfg.gate_tstr_pp}）")
    print(f"judge 讀重建影像: {judge_accuracy:.4f}   讀真實影像 {judge_reference:.4f}   差 {judge_gap:+.2f} pp（門檻 {ae_cfg.gate_judge_pp}"
          + ("" if ae_cfg.gate_judge_enforced else "，只記錄") + "）")

    passed = tstr_ok and (judge_ok or not ae_cfg.gate_judge_enforced)
    enforced = ae_cfg.enforce_gate
    print(f"閘門：{'通過' if passed else '未通過'}" + ("" if enforced else "（只記錄、不擋：plan.md §4.7 第 7 項）"))
    stats = {
        "reconstruction_tstr": gate_tstr,
        "real_ceiling": ceiling["accuracy_mean"],
        "tstr_gap_pp": tstr_gap,
        "judge_accuracy_on_reconstructions": judge_accuracy,
        "judge_accuracy_on_real": judge_reference,
        "judge_gap_pp": judge_gap,
        "reconstruction_fd": reconstruction_fd,
        "thresholds_pp": {"tstr": ae_cfg.gate_tstr_pp, "judge": ae_cfg.gate_judge_pp},
        "judge_gap_enforced": bool(ae_cfg.gate_judge_enforced),
        "tstr_gap_passed": bool(tstr_ok),
        "judge_gap_passed": bool(judge_ok),
        "passed": bool(passed),
        "enforced": bool(enforced),
        "seed_key": f"ae_gate|s{train_seed}",
    }
    if not passed and enforced:
        print()
        print("§5 Phase 3 任務 2：閘門未通過就停下來，把數字連同建議的 β_kl 或 epoch 數回報作者。")
        print(f"目前 β_kl = {profile.ae.beta_kl}、epochs = {profile.ae_train.epochs}，兩者都是 protocol constant，只有作者能改。")
    return (0 if passed or not enforced else 1), stats


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="訓練軸向 C 的自編碼器")
    parser.add_argument("--train-seed", type=int, default=0, choices=list(TRAIN_SEEDS))
    parser.add_argument("--gate", action="store_true", help="只跑重建閘門，不重新訓練")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = utc_timestamp()
    profile = get_profile(args.smoke)
    cfg = profile.ae_train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"smoke_ae_s{args.train_seed}" if args.smoke else f"ae_s{args.train_seed}"

    print("=== 設定 ===")
    print(f"argv       : {' '.join(sys.argv)}")
    print(f"train_seed : {args.train_seed}")
    print(f"profile    : {profile.name}")
    print(f"device     : {device}")
    side = profile.ae.image_size // 4
    print(f"latent     : z_ch {profile.ae.z_channels} @ {side}x{side}，channels {profile.ae.channels}")
    print(f"budget     : {cfg.epochs} epochs, batch {cfg.batch_size}, lr {cfg.lr}, beta_kl {profile.ae.beta_kl}")

    if args.gate:
        path = CHECKPOINT_DIR / f"{run_name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"缺少 {path}；請先訓練自編碼器")
        payload = torch.load(path, map_location=device, weights_only=False)
        model = Autoencoder(profile.ae).to(device)
        model.load_state_dict(payload["model"])
        model.eval()
        print(f"\n=== 重建閘門（{path}）===")
        code, stats = run_gate(model, profile, device, args.train_seed)
        summary_path = TRAIN_RESULTS_DIR / f"{run_name}.json"
        if stats is not None and not args.smoke and summary_path.exists():
            # 同一個 checkpoint 的重新量測寫回既有的摘要（摘要本來就是可覆寫的紀錄）
            summary = read_json(summary_path)
            summary["gate"] = stats
            write_json(summary_path, summary, overwrite=True)
            print(f"已把閘門的數字寫回 {summary_path}")
        return code

    train_split = load_split("train", device=device)
    test_split = load_split("test", device=device)
    if profile.smoke:
        train_split = per_class_subset(train_split, 32, seed=args.train_seed)
        test_split = per_class_subset(test_split, 16, seed=args.train_seed)
    print(f"train set  : {len(train_split)} 張")

    # 先播種再建構，初始化才由訓練種子決定（與 §4.5 對擴散網路的要求一致）。
    seed_everything(args.train_seed)
    model = Autoencoder(profile.ae).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    data_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"ae_data|s{args.train_seed}"))
    noise_gen = torch.Generator(device=device).manual_seed(derive_seed(f"ae_noise|s{args.train_seed}"))

    print("\n=== 訓練 ===")
    epoch_losses: list[float] = []
    total_seconds = 0.0
    model.train()
    for epoch in range(cfg.epochs):
        epoch_start = time.perf_counter()
        losses: list[float] = []
        for images, _ in iter_batches(train_split, cfg.batch_size, generator=data_gen, drop_last=True):
            recon, mu, logvar = model(images, noise_gen)
            loss, parts = ae_loss(recon, images, mu, logvar, profile.ae.beta_kl)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # 梯度裁剪：`grad_clip` 由 profile 給。主資料集目錄是 1.0（與擴散網路相同），因為這個配方在 30 個 epoch 裡
            # 會偶發地被單一批次的巨大梯度打飛（CHANGELOG 2026-09-22-05）；MNIST 與另外兩個 CIFAR-10 目錄是 None（不裁剪），
            # 它們已有的自編碼器就是這樣訓練的，改掉會讓重跑得到另一個網路。
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            losses.append(parts["loss"])
        elapsed = time.perf_counter() - epoch_start
        total_seconds += elapsed
        mean_loss = sum(losses) / max(len(losses), 1)
        epoch_losses.append(mean_loss)
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss {mean_loss:.4f}  mse {parts['mse']:.4f}  kl {parts['kl']:.1f}  {elapsed:.1f}s", flush=True)

    print("\n=== 量測 ===")
    metrics = reconstruction_metrics(model, test_split, batch_size=512)
    scale_factor, latent_std = measure_scale_factor(
        model, train_split, seed=ae_scale_seed(args.train_seed), batch_size=512, device=device
    )
    print(f"test MSE/影像 : {metrics['test_mse_per_image']:.4f}")
    print(f"test PSNR     : {metrics['test_psnr_db']:.2f} dB")
    print(f"test KL/影像  : {metrics['test_kl_per_image']:.2f}")
    print(f"潛碼 std      : {latent_std:.4f}  ->  scale_factor {scale_factor:.4f}")
    print(f"訓練秒數      : {total_seconds:.1f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": profile.ae,
            "scale_factor": scale_factor,
            "train_seed": args.train_seed,
        },
        CHECKPOINT_DIR / f"{run_name}.pt",
    )
    if args.smoke:
        # 與 `scripts/train.py` 同一個慣例：smoke 會寫出 `smoke_` 前綴的 checkpoint
        # （潛空間的 smoke 訓練需要它），但不寫結果 JSON——那是正式執行才有的東西。
        print(f"\nsmoke 模式：已寫入 {CHECKPOINT_DIR / f'{run_name}.pt'}，不寫結果 JSON")
        return 0

    payload = {
        "kind": "autoencoder",
        "train_seed": args.train_seed,
        "params": sum(p.numel() for p in model.parameters()),
        "params_decoder": sum(p.numel() for p in model.decoder.parameters()),
        "epochs": cfg.epochs,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
        "epoch_losses": epoch_losses,
        "ae_train_seconds": total_seconds,
        "scale_factor": scale_factor,
        "latent_std": latent_std,
        **metrics,
        "metadata": metadata_block(
            start_timestamp=start,
            config=profile,
            seeds={"train": args.train_seed},
            checkpoint=str(CHECKPOINT_DIR / f"{run_name}.pt"),
        ),
    }
    out = TRAIN_RESULTS_DIR / f"{run_name}.json"
    write_json(out, payload, overwrite=True)
    print(f"已寫入 {CHECKPOINT_DIR / f'{run_name}.pt'} 與 {out}")

    # 訓練完就跑閘門，並用回傳碼把結果帶出去（與 reference.py --judge 的 99% 門檻同一個作法）：
    # 閘門沒過就不該有人接著訓練潛空間擴散，因為那樣量到的差距分不清是誰造成的。
    # 閘門的數字另外寫回訓練摘要的 `gate`：先導只記錄、不擋，作者要從紀錄讀它（plan.md §4.7 第 7 項）。
    print("\n=== 重建閘門（§5 Phase 3 任務 2）===")
    code, stats = run_gate(model, profile, device, args.train_seed)
    if stats is not None:
        payload["gate"] = stats
        write_json(out, payload, overwrite=True)
        print(f"已把閘門的數字寫進 {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
