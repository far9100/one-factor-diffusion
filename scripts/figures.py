# V 系列圖的產生器（figures.md §0、§2.2）。
"""從 checkpoint 與生成集合畫出 V 系列的圖。

與 `aggregate.py` 嚴格分工（figures.md §0 規則 1）：這支腳本**不計算任何指標**，
只把已經存在的東西畫出來；`aggregate.py` 反過來只讀 `results/`，永遠不載入 checkpoint。
分開的理由是可追溯性——表格裡的每個數字都必須能回到某個 JSON，而如果畫圖的腳本
也能算指標，圖上就可能出現一個沒有人記錄過的數字。

Caption 一律是繁體中文，寫進 `figures_log.json` 與 `index.html`，**不燒進 PNG**
（規則 2）：matplotlib 的預設字型沒有中文字符，而這台機器上僅有的中文字型是
Windows 系統字型，燒進去會讓圖在別台機器上變成豆腐框。PNG 裡只留數字與 ASCII 標籤。

Phase 1F 只有基準模型的 V4、V6、V10；其餘依 figures.md §3 隨各軸向接上。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")  # 無視窗環境；必須在 pyplot 之前設定
import matplotlib.pyplot as plt
import numpy as np
import torch

from genlab.config import Profile, get_profile
from genlab.data import from_uint8, to_uint8
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.ddpm import ancestral_sample
from genlab.diffusion.schedule import NoiseSchedule
from genlab.nn.unet import UNet
from genlab.training import CHECKPOINT_DIR, load_ema_model
from genlab.utils import derive_seed, git_commit, read_json, setup_runtime, write_json

FIGURES_DIR = Path("figures")
LOG_PATH = FIGURES_DIR / "figures_log.json"


# --------------------------------------------------------------------------------------
# 繪圖：帶標籤的那一層（figures.md §0 規則 5）
# --------------------------------------------------------------------------------------


def labelled_grid(
    images: torch.Tensor,
    path: Path,
    *,
    rows: int,
    cols: int,
    col_labels: list[str],
    row_labels: list[str],
    col_title: str = "",
    row_title: str = "",
) -> Path:
    """把 (rows·cols, 1, H, W) 的影像排成帶座標軸標籤的一張圖。

    為什麼不用 `utils.save_image_grid`：那一層是原生 28 px、不放大、也沒有文字能力，
    對 V1／V2／V3 這種純網格剛好，但 V4 的七個 w、V6 的十一個時間步，
    沒有標籤根本讀不出來——而 28 px 的格子裡塞不進任何字。

    做法是把整批影像先拼成一張大圖再 `imshow`，標籤放在座標軸上。
    `interpolation="nearest"` 保證放大時不會插值，看到的仍然是原始像素。
    """
    array = images.detach().cpu().float().add(1.0).div(2.0).clamp(0.0, 1.0).numpy()
    array = array[:, 0]  # 灰階，去掉通道維
    height, width = array.shape[-2:]

    pad = 1
    canvas = np.full(
        (rows * (height + pad) + pad, cols * (width + pad) + pad), 0.35, dtype=np.float32
    )
    for index in range(min(rows * cols, array.shape[0])):
        r, c = divmod(index, cols)
        top = pad + r * (height + pad)
        left = pad + c * (width + pad)
        canvas[top : top + height, left : left + width] = array[index]

    # 每格約 0.32 吋：28 px 的圖放大到看得清楚，整張又不會大到幾 MB。
    fig_w = max(cols * 0.34 + 1.1, 3.0)
    fig_h = max(rows * 0.34 + 0.9, 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.imshow(canvas, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")

    ax.set_xticks([pad + c * (width + pad) + width / 2 for c in range(cols)])
    ax.set_xticklabels(col_labels, fontsize=7)
    ax.set_yticks([pad + r * (height + pad) + height / 2 for r in range(rows)])
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if col_title:
        ax.set_xlabel(col_title, fontsize=8)
    if row_title:
        ax.set_ylabel(row_title, fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def quantised(samples: torch.Tensor) -> torch.Tensor:
    """走與生成集合完全相同的量化路徑。

    圖上看到的必須就是評估會用到的那種影像；少了這一步，圖會比實際結果好一點點，
    而那一點點正好是 uint8 量化丟掉的部分。
    """
    return from_uint8(to_uint8(samples))


# --------------------------------------------------------------------------------------
# 共用的取樣設定
# --------------------------------------------------------------------------------------


def figure_noise(
    figure_id: str, shape: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    """圖用噪音：每張圖抽一次，由 `sha("figure|{id}")` 決定（規則 3）。

    固定噪音是這幾張圖能成立的前提。V4 的每一列必須是同一個 x_T 在不同 w 下的結果，
    否則看到的差異裡混著「換了噪音」；V6 同理。
    """
    generator = torch.Generator(device=device).manual_seed(derive_seed(f"figure|{figure_id}"))
    return torch.randn(shape, generator=generator, device=device)


def load_baseline(profile: Profile, device: torch.device, smoke: bool) -> tuple[UNet, NoiseSchedule]:
    name = "smoke_ddpm_unet_pixel" if smoke else "ddpm_unet_pixel"
    path = CHECKPOINT_DIR / f"{name}_s0.pt"
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}；V4／V6／V10 需要基準模型的 checkpoint")
    model = load_ema_model(UNet(profile.unet), path, device)
    return model, NoiseSchedule(profile.schedule, device=device)


def throwaway_generator(device: torch.device) -> torch.Generator:
    """給 x_init 已指定、η = 0 的取樣器用：它不會抽任何雜訊，但簽章要求要有。"""
    return torch.Generator(device=device).manual_seed(0)


# --------------------------------------------------------------------------------------
# 產生器
# --------------------------------------------------------------------------------------

# V4 的 w 欄位：協定的 w_grid 再加上 w = 0（無條件分支）。
V4_WEIGHTS = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)


def make_v4(profile: Profile, device: torch.device, smoke: bool) -> dict:
    """V4：guidance 的視覺掃描。十列各一個固定 x_T，七欄是不同的 w。"""
    model, schedule = load_baseline(profile, device, smoke)
    steps = profile.figures.vis_steps
    shape = (10, profile.unet.in_channels, 28, 28)

    noise = figure_noise("V4", shape, device)
    labels = torch.arange(10, device=device)

    columns = []
    for w in V4_WEIGHTS:
        columns.append(
            quantised(
                ddim_sample(
                    model, schedule, shape, labels, steps=steps, w=w,
                    generator=throwaway_generator(device), device=device, x_init=noise,
                )
            ).cpu()
        )
    # 列 = 類別、欄 = w，所以要沿著列把七個結果交錯起來。
    stacked = torch.stack(columns, dim=1).reshape(-1, *shape[1:])

    path = FIGURES_DIR / "guidance_visual_ddpm_unet_pixel.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(V4_WEIGHTS),
        col_labels=[f"w={w:g}" for w in V4_WEIGHTS],
        row_labels=[str(c) for c in range(10)],
        col_title=f"guidance weight (DDIM-{steps})", row_title="class",
    )
    return {
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / "ddpm_unet_pixel_s0.pt")],
        "sampler": f"ddim{steps}",
        "caption": (
            f"V4 guidance 視覺掃描（基準 DDPM，種子 0，DDIM-{steps}）。"
            "每一列是同一個 x_T，只有 guidance 權重不同，所以看到的差異全部來自 w。"
            "w = 0 是無條件分支——那一欄畫出什麼都不奇怪，因為它根本沒有收到類別；"
            "w = 1 是純條件生成（本專案的慣例：w = 1 表示不加 guidance）。"
            "w 往上，筆畫變粗、字形往該類別的典型樣貌靠攏，多樣性同時下降，"
            "這個取捨就是 §6 要掃 w 的原因。"
        ),
    }


def make_v6(profile: Profile, device: torch.device, smoke: bool) -> dict:
    """V6：去噪軌跡。祖先取樣走完 T 步，沿路取 11 個快照。"""
    model, schedule = load_baseline(profile, device, smoke)
    total = schedule.num_timesteps
    shape = (10, profile.unet.in_channels, 28, 28)

    noise = figure_noise("V6", shape, device)
    labels = torch.arange(10, device=device)

    # t = T−1, 0.9T, …, 0.1T, 0。用 on_step 取快照，才不必為了畫圖再抄一份取樣迴圈。
    wanted = [total - 1] + [int(round(total * frac)) for frac in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)] + [0]
    wanted = sorted(set(wanted), reverse=True)
    targets = set(wanted)
    captured: dict[int, torch.Tensor] = {}

    def on_step(step: int, x: torch.Tensor) -> None:
        if step in targets:
            captured[step] = x.detach().clone()

    ancestral_sample(
        model, schedule, shape, labels, w=profile.figures.vis_w,
        generator=throwaway_generator(device), device=device, x_init=noise, on_step=on_step,
    )

    columns = [quantised(captured[t]).cpu() for t in wanted]
    stacked = torch.stack(columns, dim=1).reshape(-1, *shape[1:])

    path = FIGURES_DIR / "trajectory_ddpm_unet_pixel.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(wanted),
        col_labels=[f"t={t}" for t in wanted],
        row_labels=[str(c) for c in range(10)],
        col_title=f"denoising step (ancestral-{total})",
        row_title="class",
    )
    return {
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / "ddpm_unet_pixel_s0.pt")],
        "sampler": f"ancestral{total}",
        "caption": (
            f"V6 去噪軌跡（基準 DDPM，種子 0，ancestral-{total}，w = {profile.figures.vis_w:g}）。"
            "每一列是同一次取樣的同一張影像，欄位是沿著反向過程取的快照，由純雜訊走到 x_0。"
            "這張圖是關於取樣器本身，所以用的是協定取樣器而不是視覺化用的 DDIM（規則 3）。"
            "數字的輪廓在後半段才浮現，前半段看起來仍是雜訊——這正是 §4.6 不對 x̂_0 做 clip 的地方："
            "1/√ᾱ_t 在 t 接近 T 時高達約 158，早期的 x̂_0 估計本來就極不穩定。"
        ),
    }


def make_v10(profile: Profile, device: torch.device, smoke: bool) -> dict:
    """V10：兩個 x_T 之間的球面內插，八欄。"""
    model, schedule = load_baseline(profile, device, smoke)
    steps = profile.figures.vis_steps
    rows, cols = 5, 8
    shape = (rows, profile.unet.in_channels, 28, 28)

    pair = figure_noise("V10", (2, *shape[1:]), device)
    labels = torch.arange(rows, device=device)
    fractions = torch.linspace(0.0, 1.0, cols)

    columns = []
    for frac in fractions:
        x_init = slerp(pair[0], pair[1], float(frac)).unsqueeze(0).repeat(rows, 1, 1, 1)
        columns.append(
            quantised(
                ddim_sample(
                    model, schedule, shape, labels, steps=steps, w=profile.figures.vis_w,
                    generator=throwaway_generator(device), device=device, x_init=x_init,
                )
            ).cpu()
        )
    stacked = torch.stack(columns, dim=1).reshape(-1, *shape[1:])

    path = FIGURES_DIR / "interpolation.png"
    labelled_grid(
        stacked, path, rows=rows, cols=cols,
        col_labels=[f"{float(f):.2f}" for f in fractions],
        row_labels=[str(c) for c in range(rows)],
        col_title=f"slerp fraction (DDIM-{steps}, baseline)", row_title="class",
    )
    return {
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / "ddpm_unet_pixel_s0.pt")],
        "sampler": f"ddim{steps}",
        "caption": (
            f"V10 噪音內插（基準 DDPM，種子 0，DDIM-{steps}，w = {profile.figures.vis_w:g}）。"
            "兩端是兩個獨立抽出的 x_T，中間各欄是它們的球面內插；每一列用同一組 x_T、只有類別不同。"
            "用球面而不是直線內插，是因為高維高斯的質量集中在半徑 √d 的薄殼上，"
            "直線內插的中點範數會縮小約 √2 倍，落到模型訓練時沒見過的區域。"
            "影像沿著欄位連續變形而不是跳變，說明 η = 0 的 DDIM 確實把噪音連續地映到影像；"
            "祖先取樣做不出這張圖，因為它每一步都會另外注入雜訊。"
            f"兩端的差異之所以不大，是 guidance 在 w = {profile.figures.vis_w:g} 下把樣本拉向類別的典型樣貌——"
            "同一件事在 V4 裡表現為 w 變大時多樣性下降。這裡用 w_main 而不是 w = 1，"
            "是為了與其餘每一張圖比較的對象一致。"
            "Flow Matching 的第二個區塊在 Phase 4 補上。"
        ),
    }


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """球面線性內插。

    高維高斯的樣本幾乎全部落在半徑 √d 的薄殼上。直線內插的中點範數會掉到約 0.71 倍，
    那是模型在訓練中從沒見過的區域，畫出來會偏灰偏糊——那是內插方法的假象，
    不是「模型在兩個樣本之間沒有學好」。球面內插保住範數，才問得到原本想問的問題。
    """
    a_flat, b_flat = a.flatten(), b.flatten()
    cos = torch.clamp(
        torch.dot(a_flat, b_flat) / (a_flat.norm() * b_flat.norm()), -1.0, 1.0
    )
    omega = torch.arccos(cos)
    if float(omega.abs()) < 1e-6:
        return a * (1.0 - t) + b * t
    sin = torch.sin(omega)
    return (torch.sin((1.0 - t) * omega) / sin) * a + (torch.sin(t * omega) / sin) * b


# figure id → (產生函式, 需要的輸入的說明)
REGISTRY = {
    "V4": (make_v4, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V6": (make_v6, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V10": (make_v10, "checkpoints/ddpm_unet_pixel_s0.pt"),
}


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生 V 系列的圖（figures.md §2.2）")
    parser.add_argument("--only", default=None, help="只重畫一張，例如 --only V4")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    requested = [args.only] if args.only else list(REGISTRY)
    unknown = [name for name in requested if name not in REGISTRY]
    if unknown:
        raise SystemExit(f"未知的圖 {unknown}；本階段有 {list(REGISTRY)}")

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")
    print(f"figures : {requested}")

    # 逐張更新而不是整份覆寫：--only 重畫一張時，其餘的紀錄必須留著。
    log = read_json(LOG_PATH) if LOG_PATH.exists() else {}
    log.setdefault("figures", {})

    print("\n=== 產生 ===")
    for name in requested:
        producer, needs = REGISTRY[name]
        start = time.perf_counter()
        record = producer(profile, device, args.smoke)
        seconds = time.perf_counter() - start
        record.update(
            {
                "figure_id": name,
                "seed_key": f"figure|{name}",
                "seed": derive_seed(f"figure|{name}"),
                "seconds": seconds,
                "profile": profile.name,
                "git_commit": git_commit(),
                "requires": needs,
            }
        )
        log["figures"][name] = record
        print(f"{name:4s} {record['file']}  {seconds:.1f} 秒")

    log["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # figures/ 底下是衍生檔，允許覆寫（figures.md §0 規則 7）。
    write_json(LOG_PATH, log, overwrite=True)
    print(f"\n已寫入 {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
