# 從一個 checkpoint 取樣並存成類別網格（plan.md §3.4、§5 Phase 1 任務 5）。
"""肉眼檢查用的取樣腳本。

指標會告訴你數字是多少，但不會告訴你「模型其實在畫別的類別」或「樣本全是雜訊」。
每列固定是同一個類別，所以一眼就能看出條件生成是否真的在起作用——
如果某一列畫的不是那個類別，那不是指標的問題，是標籤接錯了。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from genlab import registry
from genlab.config import get_profile
from genlab.data import from_uint8, to_uint8
from genlab.diffusion.schedule import NoiseSchedule
from genlab.matrix import COMBINATION_MODELS, DIFFUSION_MODELS, DIFFUSION_SAMPLERS, Cell
from genlab.training import SAMPLES_DIR, load_ema_model
from genlab.utils import clip_stats, save_image_grid, setup_runtime, timed


# §5 Phase 1 任務 5 規定的 10×8 類別網格：每類八張。
PER_CLASS = 8


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="從 checkpoint 取樣並存成 10×8 類別網格")
    parser.add_argument("--checkpoint", required=True)
    # 網路由登錄表依 --model 建（§4.8）；checkpoint 的路徑仍由使用者給，冒煙與正式的都能看。
    parser.add_argument("--model", default="ddpm_unet_pixel", choices=list(DIFFUSION_MODELS) + list(COMBINATION_MODELS))
    parser.add_argument("--sampler", default="ancestral", choices=list(DIFFUSION_SAMPLERS))
    parser.add_argument("--steps", type=int, default=None, help="預設：ancestral 用協定的 T，其餘取樣器用 50")
    parser.add_argument("--w", type=float, default=2.0)
    parser.add_argument("--out", default=None, help="輸出路徑；未給則放在 samples/ 下")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schedule = NoiseSchedule(profile.schedule, device=device)
    default_steps = schedule.num_timesteps if args.sampler == "ancestral" else 50
    steps = args.steps if args.steps is not None else default_steps

    print("=== 設定 ===")
    print(f"argv       : {' '.join(sys.argv)}")
    print(f"checkpoint : {args.checkpoint}")
    print(f"model      : {args.model}")
    print(f"sampler    : {args.sampler}  steps {steps}")
    print(f"w          : {args.w}")
    print(f"per class  : {PER_CLASS}")
    print(f"device     : {device}")

    if args.sampler == "ancestral" and steps != schedule.num_timesteps:
        raise ValueError(
            f"祖先取樣會走完全部 T = {schedule.num_timesteps} 步（§4.6），不接受 --steps {steps}"
        )

    spec = registry.spec(args.model)
    if args.sampler not in spec.samplers:
        # `diffusion_sampler` 只看取樣器的名字：ε 模型配 euler 或 heun 會把 ε 當成速度去積分，圖照樣畫得出來。
        raise ValueError(f"模型 {args.model} 沒有取樣器 {args.sampler!r}（§4.8 允許的是 {spec.samplers}）")
    model = load_ema_model(registry.build_network(args.model, profile), args.checkpoint, device)
    # 潛空間模型的取樣器輸出是潛碼，要先解碼回像素（§4.6）。
    wrapper = registry.load_autoencoder(profile, args.smoke, device) if spec.space == "latent" else None
    sample_shape = wrapper.latent_shape if wrapper is not None else profile.data.image_shape

    # 每列一個類別：labels 依類別排序，網格的 nrow 設為每類張數。
    labels = torch.arange(10, dtype=torch.int64, device=device).repeat_interleave(PER_CLASS)
    generator = torch.Generator(device=device).manual_seed(0)

    # 走與 evaluate.py 相同的派工（`registry.diffusion_sampler`），這裡看到的取樣器就是評估用的那個。
    # 種子 0 只是為了組出一個合法的 Cell；取樣的隨機性來自上面的 generator。
    sampler = registry.diffusion_sampler(Cell(args.model, args.sampler, steps, args.w, 0), model, schedule)

    print("\n=== 取樣 ===")
    with timed() as clock:
        shape = (labels.shape[0], *sample_shape)
        samples = sampler(shape=shape, labels=labels, w=args.w, generator=generator, device=device)
        if wrapper is not None:
            samples = wrapper.decode(samples)
    print(f"{labels.shape[0]} 張，{clock['seconds']:.1f} 秒")

    # 走與生成集合完全相同的量化路徑，網格看到的才是評估實際會用到的影像。
    images = from_uint8(to_uint8(samples))

    out = Path(args.out) if args.out else SAMPLES_DIR / f"grid_{args.sampler}{steps}_w{args.w:.1f}.png"
    save_image_grid(images, out, nrow=PER_CLASS)
    print(f"已寫入 {out}")

    # 真正該量的是「量化時被截斷的比例」，也就是取樣器輸出落在 [-1, 1] 之外的部分。
    # 數「uint8 為 0 或 255 的像素」是錯的：MNIST 約有四分之三是純黑背景，
    # 那個數字會被背景主導，完全看不出截斷。
    # §4.6 規定取樣器不 clip，所以高 guidance 權重下的劣化會表現在這裡，
    # 而這個數字讓那個劣化可以歸因，而不是只能說「w=5 的樣本比較差」。
    stats = clip_stats(samples)
    print(
        f"量化時被截斷的像素比例：{stats['clip_fraction']:.4f}"
        f"（最大絕對值 {stats['max_abs']:.2f}，非有限值 {stats['nonfinite_count']}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
