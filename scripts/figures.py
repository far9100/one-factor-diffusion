# V 系列圖的產生器（plan.md §4.10）。
"""從 checkpoint 與生成集合畫出 V 系列的圖。

與 `aggregate.py` 嚴格分工（plan.md §4.10 規則 1）：這支腳本**不計算任何指標**，
只把已經存在的東西畫出來；`aggregate.py` 反過來只讀 `results/`，永遠不載入 checkpoint。
分開的理由是可追溯性——表格裡的每個數字都必須能回到某個 JSON，而如果畫圖的腳本
也能算指標，圖上就可能出現一個沒有人記錄過的數字。

Caption 一律是繁體中文，寫進 `figures_log.json` 與 `index.html`，**不燒進 PNG**
（規則 2）：matplotlib 的預設字型沒有中文字符，而這台機器上僅有的中文字型是
Windows 系統字型，燒進去會讓圖在別台機器上變成豆腐框。PNG 裡只留數字與 ASCII 標籤。

每個產生器只畫得出它的輸入已經存在的圖：缺 checkpoint 就跳過該模型，
缺格位就跳過該格，所以同一支腳本在任何一個階段都跑得完。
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
import torch.nn.functional as F

from genlab.config import Profile, get_profile, run_marker
from genlab.data import from_uint8, load_split, to_uint8
from genlab.diffusion.ddim import ddim_sample
from genlab.diffusion.ddpm import ancestral_sample
from genlab.diffusion.flow import euler_sample
from genlab.diffusion.latent import load_latent_wrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab import registry
from genlab.matrix import AXIS_BY_MODEL_SAMPLER, DIFFUSION_MODELS, cell_knob, main_knob_value
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.unet import UNet
from genlab.training import CHECKPOINT_DIR, SAMPLES_DIR
from genlab.eval import guidance_branches, guidance_vector
from genlab.generate import generated_paths, generated_root, load_generated
from genlab.utils import (
    CELLS_DIR,
    FIGURES_DIR,
    TRAIN_RESULTS_DIR,
    derive_seed,
    git_commit,
    read_json,
    save_image_grid,
    setup_runtime,
    write_json,
)

LOG_PATH = FIGURES_DIR / "figures_log.json"


def use_smoke_outputs() -> None:
    """冒煙模式的 V 圖與 `figures_log.json` 寫到 `figures/smoke/`（Phase 9 任務 8）。

    正式的 PNG 與 log 是追蹤中的紀錄，檔名又不帶 smoke 前綴：冒煙設定畫出來的 100 張影像會在下一個 commit 裡
    悄悄取代真的圖，而且沒有任何錯誤訊息。所有 producer 都在呼叫時才讀 `FIGURES_DIR`，所以換掉模組層的這兩個名字就夠了。
    """
    global FIGURES_DIR, LOG_PATH
    FIGURES_DIR = FIGURES_DIR / "smoke"
    LOG_PATH = FIGURES_DIR / "figures_log.json"

# 每個模型的**協定取樣器**，由登錄表給（§4.8）。V1、V3、V11 都是「每個模型一張」，所以要用這張表
# 而不是五個主設定——五個主設定裡 baseline 與 ddim50 是同一個模型，
# 用它挑會讓兩格搶同一個檔名 `samples_ddpm_unet_pixel_w2.0.png`，後寫的蓋掉先寫的。
PROTOCOL_CELLS = registry.protocol_cells()


def model_axis(model_name: str) -> str:
    """一個模型在它的協定取樣器下屬於哪個軸向（§4.8 的對照表）。

    每筆圖紀錄都帶著它的軸向，`aggregate.py` 才分得出「V1 的哪一張屬於軸向 B」——
    依圖 id 分組會把四個模型的 V1 全部塞進基準那一組，做完一個軸向之後
    那個軸向在檢視頁上還是空的。
    """
    return AXIS_BY_MODEL_SAMPLER[(model_name, PROTOCOL_CELLS[model_name][0])]


def is_protocol_cell(cell: dict, profile: Profile) -> bool:
    """這一格是不是某個模型在旋鈕主值（w_main／tau_main／psi_main）、種子 0 上的協定設定。

    旋鈕由 `cell_id` 反解（§4.8），不讀 JSON 的欄位：較早的格位 JSON（Phase 8 之前寫的）沒有 `knob` 鍵，
    ψ = ∞ 的 `knob_value` 又是 null，只有 cell_id 對每一格都可靠。
    """
    knob, value = cell_knob(cell)
    if value != main_knob_value(knob, profile.evaluation) or cell["train_seed"] != 0:
        return False
    return PROTOCOL_CELLS.get(cell["model"]) == (cell["sampler"], cell["steps"])


def knob_text(cell: dict) -> str:
    """`w2.0`、`tau1.0`、`psiinf`：檔名與 caption 用的旋鈕字串，就是 cell_id 的第三段。"""
    return cell["cell_id"].split("-")[2]


# --------------------------------------------------------------------------------------
# 繪圖：帶標籤的那一層（plan.md §4.10 規則 5）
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
    """把 (rows·cols, C, H, W) 的影像排成帶座標軸標籤的一張圖（C = 1 灰階或 3 彩色）。

    為什麼不用 `utils.save_image_grid`：那一層是原生解析度、不放大、也沒有文字能力，
    對 V1／V2／V3 這種純網格剛好，但 V4 的七個 w、V6 的十一個時間步，
    沒有標籤根本讀不出來——而 28 或 32 px 的格子裡塞不進任何字。

    做法是把整批影像先拼成一張大圖再 `imshow`，標籤放在座標軸上。
    `interpolation="nearest"` 保證放大時不會插值，看到的仍然是原始像素。

    通道數由輸入決定：MNIST 是 1、CIFAR-10 是 3。灰階走 `cmap="gray"`、
    彩色走 (H, W, 3) 的 RGB 畫布；兩者的留白都是同一個灰，格線看起來才一樣。
    """
    array = images.detach().cpu().float().add(1.0).div(2.0).clamp(0.0, 1.0).numpy()
    channels = array.shape[1]
    if channels == 1:
        array = array[:, 0]  # 灰階，去掉通道維
    else:
        array = array.transpose(0, 2, 3, 1)  # (N, C, H, W) → (N, H, W, C)，matplotlib 的 RGB 排法
    height, width = array.shape[1:3]

    pad = 1
    shape = (rows * (height + pad) + pad, cols * (width + pad) + pad)
    canvas = np.full(shape if channels == 1 else (*shape, channels), 0.35, dtype=np.float32)
    for index in range(min(rows * cols, array.shape[0])):
        r, c = divmod(index, cols)
        top = pad + r * (height + pad)
        left = pad + c * (width + pad)
        canvas[top : top + height, left : left + width] = array[index]

    # 每格約 0.32 吋：原生 28／32 px 的圖放大到看得清楚，整張又不會大到幾 MB。
    fig_w = max(cols * 0.34 + 1.1, 3.0)
    fig_h = max(rows * 0.34 + 0.9, 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.imshow(canvas, cmap="gray" if channels == 1 else None, vmin=0.0, vmax=1.0, interpolation="nearest")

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


def pixel_shape(profile: Profile) -> tuple[int, int, int]:
    """像素空間裡一張影像的形狀 (C, H, W)：MNIST 是 (1, 28, 28)、CIFAR-10 是 (3, 32, 32)。

    每個 producer 都經這裡取形狀而不寫死數字：同一支腳本要在 MNIST 與 CIFAR-10 的目錄裡畫同一組 V 圖，
    寫死任何一組數字都會讓另一個資料集的 `reshape` 直接失敗。
    """
    return (profile.data.channels, profile.data.image_size, profile.data.image_size)


def noise_shape(profile: Profile, wrapper) -> tuple[int, int, int]:
    """取樣器吃的形狀：潛空間模型是包裝給的 `latent_shape`，其餘就是像素形狀。"""
    return wrapper.latent_shape if wrapper else pixel_shape(profile)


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


def load_trained(
    model_name: str, profile: Profile, device: torch.device, smoke: bool
) -> tuple[UNet, NoiseSchedule, object]:
    """載入某個模型（種子 0）的 EMA 權重，回傳 (模型, 排程, 潛空間包裝或 None)。

    回傳三元組而不是兩元組，是因為 V4 與 V6 是「每個模型一張」（§4.10），
    而軸向 C 的取樣器輸出是潛碼——畫圖前必須先解碼。包裝跟著模型一起交出來，
    呼叫端就不必自己判斷「這個模型要不要解碼」。

    找不到 checkpoint（或它需要的自編碼器）時回 `None`（由呼叫端處理），而不是丟例外：
    圖錄是隨階段長出來的，尚未訓練的模型跳過就好，不該讓整批圖產不出來。
    網路怎麼建、從哪裡載，問登錄表。
    """
    if not registry.checkpoint_path(model_name, 0, smoke).exists():
        return None, None, None
    if registry.spec(model_name).space == "latent" and not registry.autoencoder_path(smoke).exists():
        return None, None, None
    loaded = registry.load_trained(model_name, 0, profile, device, smoke)
    schedule = NoiseSchedule(profile.schedule, device=device)
    return loaded.network, schedule, loaded.wrapper


def load_baseline(profile: Profile, device: torch.device, smoke: bool) -> tuple[UNet, NoiseSchedule]:
    """基準模型（V5 與 V10 只畫基準，所以留這個薄包裝）。"""
    model, schedule, _ = load_trained("ddpm_unet_pixel", profile, device, smoke)
    if model is None:
        raise FileNotFoundError("缺少基準模型的 checkpoint；V5／V10 需要它")
    return model, schedule


def throwaway_generator(device: torch.device) -> torch.Generator:
    """給 x_init 已指定、η = 0 的取樣器用：它不會抽任何雜訊，但簽章要求要有。"""
    return torch.Generator(device=device).manual_seed(0)


# 用速度而不是 ε 當目標的模型，由登錄表給。目前只有軸向 B，但寫成集合是為了讓「哪些模型不走 DDIM」
# 只有這一處在回答——散在各個產生器裡的話，只改其中一處就會讓兩張圖用不同的取樣器。
FLOW_MODELS = registry.flow_models()


def visual_sample(
    model_name: str, model, schedule, shape, labels, *, steps: int, w: float, device, x_init, on_step=None
):
    """依 §4.10 規則 3 挑視覺化取樣器並跑一次：ε 模型用 DDIM，Flow Matching 用 Euler。

    兩者的介面差一個 `schedule`（Flow Matching 沒有雜訊排程），所以不能直接互換；
    這個薄包裝把差別關在一個地方。`x_init` 對 DDIM 是 x_T、對 Euler 是 x_0——
    同一個高斯抽樣，位在路徑的相反兩端，用它的圖（V5、V10）必須在 caption 講明。

    只給擴散模型：Phase 8 的 VAE／GAN 沒有多步的取樣路徑，V4／V5／V6／V7／V10 不畫它們
    （§4.10），把它們送進 DDIM 會算出一堆合法尺寸但毫無意義的影像，所以直接拒絕。
    """
    if not registry.spec(model_name).is_diffusion:
        raise ValueError(f"{model_name!r} 不是擴散模型，沒有 DDIM／Euler 的視覺化路徑（§4.10 規則 3）")
    if model_name in FLOW_MODELS:
        return euler_sample(
            model, shape, labels, steps=steps, w=w,
            generator=throwaway_generator(device), device=device, x_init=x_init, on_step=on_step,
        )
    return ddim_sample(
        model, schedule, shape, labels, steps=steps, w=w,
        generator=throwaway_generator(device), device=device, x_init=x_init, on_step=on_step,
    )


# --------------------------------------------------------------------------------------
# 產生器
# --------------------------------------------------------------------------------------

# V4 的 w 欄位：協定的 w_grid 再加上 w = 0（無條件分支）。
V4_WEIGHTS = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)


def make_v4(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V4：guidance 的視覺掃描，每個擴散模型一張。十列各一個固定 x_T，七欄是不同的 w。"""
    records = []
    for model_name in DIFFUSION_MODELS:
        model, schedule, wrapper = load_trained(model_name, profile, device, smoke)
        if model is None:
            continue
        records.append(_guidance_sweep(model_name, model, schedule, wrapper, profile, device))
    return records


def _guidance_sweep(model_name, model, schedule, wrapper, profile: Profile, device) -> dict:
    steps = profile.figures.vis_steps
    # 潛空間的取樣在潛碼的形狀上進行（MNIST 是 (4, 7, 7)）；同一個圖用種子在兩個空間會抽出不同形狀的噪音，
    # caption 依 §4.10 規則 3 要說明這件事，形狀由 profile 與包裝給，不寫死。
    sample_shape = noise_shape(profile, wrapper)
    shape = (10, *sample_shape)

    noise = figure_noise("V4", shape, device)
    labels = torch.arange(10, device=device)

    vis = "Euler" if model_name in FLOW_MODELS else "DDIM"
    # 共用的那個張量對 DDIM 是 x_T、對 Euler 是 x_0：同一個高斯抽樣，路徑的相反兩端。
    start = "x_0（雜訊那一端）" if model_name in FLOW_MODELS else "x_T"
    columns = []
    for w in V4_WEIGHTS:
        out = visual_sample(
            model_name, model, schedule, shape, labels,
            steps=steps, w=w, device=device, x_init=noise,
        )
        if wrapper is not None:
            out = wrapper.decode(out)
        columns.append(quantised(out).cpu())
    # 列 = 類別、欄 = w，所以要沿著列把七個結果交錯起來。
    stacked = torch.stack(columns, dim=1).reshape(-1, *pixel_shape(profile))

    path = FIGURES_DIR / f"guidance_visual_{model_name}.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(V4_WEIGHTS),
        col_labels=[f"w={w:g}" for w in V4_WEIGHTS],
        row_labels=[str(c) for c in range(10)],
        col_title=f"guidance weight ({vis}-{steps}, {model_name})", row_title="class",
    )
    latent_note = (
        f"潛空間模型的噪音形狀與像素模型不同（{tuple(sample_shape)} 對 {pixel_shape(profile)}），"
        "所以它用的是同一個種子抽出的**另一個**張量（§4.10 規則 3）。"
        if wrapper is not None else ""
    )
    return {
        "figure_id": "V4",
        "axis": model_axis(model_name),
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / f"{model_name}_s0.pt")],
        "sampler": f"{'euler' if model_name in FLOW_MODELS else 'ddim'}{steps}",
        "caption": (
            f"V4 guidance 視覺掃描（{model_name}，種子 0，{vis}-{steps}）。"
            f"每一列是同一個 {start}，只有 guidance 權重不同，所以看到的差異全部來自 w。"
            "w = 0 是無條件分支——那一欄畫出什麼都不奇怪，因為它根本沒有收到類別；"
            "w = 1 是純條件生成（本專案的慣例：w = 1 表示不加 guidance）。"
            "w 往上，影像往該類別的典型樣貌靠攏，多樣性同時下降，"
            "這個取捨就是 §6 要掃 w 的原因。" + latent_note
        ),
    }


def make_v6(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V6：去噪軌跡，每個擴散模型一張。祖先取樣走完 T 步，沿路取 11 個快照。"""
    records = []
    for model_name in DIFFUSION_MODELS:
        model, schedule, wrapper = load_trained(model_name, profile, device, smoke)
        if model is None:
            continue
        records.append(_trajectory(model_name, model, schedule, wrapper, profile, device))
    return records


# V6 的 Flow Matching 版本用 Euler-100（§4.10 的 V6 明寫這個步數）。100 步讓
# t = 0, 0.1, …, 1 這十一個快照剛好落在整數步上，不必內插也不會取到鄰近的一步。
V6_FLOW_STEPS = 100


def _trajectory(model_name, model, schedule, wrapper, profile: Profile, device) -> dict:
    if model_name in FLOW_MODELS:
        return _flow_trajectory(model_name, model, profile, device)

    total = schedule.num_timesteps
    sample_shape = noise_shape(profile, wrapper)
    shape = (10, *sample_shape)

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

    # 潛空間的每一個快照都要先解碼才看得懂——§4.10 的 V6 明寫「每個快照解碼」。
    columns = [
        quantised(wrapper.decode(captured[t]) if wrapper else captured[t]).cpu() for t in wanted
    ]
    stacked = torch.stack(columns, dim=1).reshape(-1, *pixel_shape(profile))

    path = FIGURES_DIR / f"trajectory_{model_name}.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(wanted),
        col_labels=[f"t={t}" for t in wanted],
        row_labels=[str(c) for c in range(10)],
        col_title=f"denoising step (ancestral-{total})",
        row_title="class",
    )
    space = "潛空間（每個快照都已解碼）" if wrapper else "像素空間"
    return {
        "figure_id": "V6",
        "axis": model_axis(model_name),
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / f"{model_name}_s0.pt")],
        "sampler": f"ancestral{total}",
        "caption": (
            f"V6 去噪軌跡（{model_name}，{space}，種子 0，ancestral-{total}，w = {profile.figures.vis_w:g}）。"
            "每一列是同一次取樣的同一張影像，欄位是沿著反向過程取的快照，由純雜訊走到 x_0。"
            "這張圖是關於取樣器本身，所以用的是走完全部 T 步的祖先取樣而不是視覺化用的 DDIM（規則 3）。"
            "影像的輪廓在後半段才浮現，前半段看起來仍是雜訊——這正是 §4.6 不對 x̂_0 做 clip 的地方："
            "1/√ᾱ_t 在 t 接近 T 時高達約 158，早期的 x̂_0 估計本來就極不穩定。"
        ),
    }


def _flow_trajectory(model_name, model, profile: Profile, device) -> dict:
    """V6 的軸向 B 版本：Euler-100 沿 t = 0, 0.1, …, 1 取十一個快照。

    與 ε 模型那版有兩處刻意的不同。第一，欄位是**時間**而不是擴散步數，而且時間
    往右遞增（0 是雜訊、1 是影像）；ε 版的 t 往右遞減，但兩張圖的視覺方向一致，
    都是由雜訊走到影像。第二，t = 0 那一欄取的是 x_init 本身——取樣器的 `on_step`
    只在**走完一步之後**才回報，所以起點永遠不會經過那個鉤子。
    """
    steps = V6_FLOW_STEPS
    shape = (10, *pixel_shape(profile))
    noise = figure_noise("V6", shape, device)
    labels = torch.arange(10, device=device)

    # k 是已完成的步數，所以快照落在 t = k/steps。
    wanted = [round(steps * frac / 10) for frac in range(11)]
    targets = set(wanted)
    captured: dict[int, torch.Tensor] = {0: noise}

    def on_step(k: int, x: torch.Tensor) -> None:
        if k in targets:
            captured[k] = x.detach().clone()

    euler_sample(
        model, shape, labels, steps=steps, w=profile.figures.vis_w,
        generator=throwaway_generator(device), device=device, x_init=noise, on_step=on_step,
    )

    columns = [quantised(captured[k]).cpu() for k in wanted]
    stacked = torch.stack(columns, dim=1).reshape(-1, *pixel_shape(profile))

    path = FIGURES_DIR / f"trajectory_{model_name}.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(wanted),
        col_labels=[f"t={k / steps:.1f}" for k in wanted],
        row_labels=[str(c) for c in range(10)],
        col_title=f"flow time (Euler-{steps})",
        row_title="class",
    )
    return {
        "figure_id": "V6",
        "axis": model_axis(model_name),
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / f"{model_name}_s0.pt")],
        "sampler": f"euler{steps}",
        "caption": (
            f"V6 取樣軌跡（{model_name}，像素空間，種子 0，Euler-{steps}，"
            f"w = {profile.figures.vis_w:g}）。每一列是同一次取樣的同一張影像，"
            "欄位是沿著 ODE 取的快照：t = 0 是純雜訊、t = 1 是影像，時間往右遞增。"
            "這張圖是關於取樣器本身，所以用協定的積分器而不是視覺化用的步數（規則 3）；"
            f"步數取 {steps} 是為了讓十一個十分位剛好落在整數步上。"
            "與 ε 模型那張並排看時**不能直接比「走完幾成」**：兩條路徑的進度軸不是同一把尺。"
            "要對齊得用訊雜比——擴散在步 t 是 √(ᾱ_t/(1−ᾱ_t))、flow 在時間 s 是 s/(1−s)。"
            "擴散的 t = 300 訊雜比 0.81，等效於 flow 的 s = 0.45："
            "linear-β 把七成的步數花在訊雜比低於 0.81 的區段，所以兩張圖上"
            "「走完幾成才看得出影像」的差異主要來自**排程**。"
            "這是路徑與排程的差別，不是模型好壞的差別——§1.2 的軸向 B 提醒目標、路徑"
            "與積分器是一起換掉的。"
        ),
    }


def make_v5(profile: Profile, device: torch.device, smoke: bool) -> dict:
    """V5：同一個 x_T 在不同步數下的 DDIM 結果，五個類別 × 四個步數。

    這張圖是 F2 的視覺版，回答 F2 回答不了的問題：F2 給的是 TSTR 沿步數的曲線，
    但曲線飽和時，飽和的是**指標**，影像本身是否也停止變化？兩者不必然一致——分類器早就分得出來，
    不代表人眼看不出差別。

    每一列共用同一個高斯抽樣（兩個取樣器都是確定性的，所以同一個起點在不同步數下
    走的是同一條軌跡的不同離散化）。上半五列是基準權重上的 DDIM、下半五列是
    Flow Matching 權重上的 Euler；共用的那個張量對 DDIM 是 x_T、對 Euler 是 x_0——
    同一個抽樣，位在路徑的相反兩端。
    """
    model, schedule = load_baseline(profile, device, smoke)
    flow_model, _, _ = load_trained("fm_unet_pixel", profile, device, smoke)
    steps_grid = list(profile.evaluation.step_grid)
    rows = 5
    shape = (rows, *pixel_shape(profile))

    noise = figure_noise("V5", shape, device)
    labels = torch.arange(rows, device=device)

    def block(name: str, net) -> torch.Tensor:
        columns = [
            quantised(
                visual_sample(
                    name, net, schedule, shape, labels,
                    steps=steps, w=profile.figures.vis_w, device=device, x_init=noise,
                )
            ).cpu()
            for steps in steps_grid
        ]
        return torch.stack(columns, dim=1).reshape(-1, *shape[1:])

    blocks = [block("ddpm_unet_pixel", model)]
    row_labels = [f"ddim {c}" for c in range(rows)]
    inputs = [str(CHECKPOINT_DIR / "ddpm_unet_pixel_s0.pt")]
    samplers = ["ddim" + "/".join(str(s) for s in steps_grid)]
    if flow_model is not None:
        blocks.append(block("fm_unet_pixel", flow_model))
        row_labels += [f"euler {c}" for c in range(rows)]
        inputs.append(str(CHECKPOINT_DIR / "fm_unet_pixel_s0.pt"))
        samplers.append("euler" + "/".join(str(s) for s in steps_grid))
    stacked = torch.cat(blocks)

    path = FIGURES_DIR / "steps_visual.png"
    labelled_grid(
        stacked, path, rows=len(row_labels), cols=len(steps_grid),
        # 標籤只留數字：加上 Euler 區塊之後這張圖變成 4 欄 × 10 列，又窄又高，
        # 而 imshow 保持長寬比，每欄只剩約 0.34 吋——"100 steps" 會疊到鄰欄上。
        col_labels=[str(s) for s in steps_grid],
        row_labels=row_labels,
        col_title=(
            "sampler steps | top: DDIM on baseline, bottom: Euler on flow matching "
            f"(w = {profile.figures.vis_w:g})"
        ),
        row_title="sampler and class",
    )
    flow_note = (
        "下半五列是 Flow Matching 權重上的 Euler，類別與上半相同。"
        "**共用的那個張量對 DDIM 是 x_T、對 Euler 是 x_0**：同一個高斯抽樣，"
        "位在路徑的相反兩端，所以兩個區塊的起點在數值上完全一樣。"
        "並排比較時要記得 §1.2 對軸向 B 的提醒——目標函數、它導出的機率路徑與"
        "一階積分器是**一起**換掉的，兩個區塊的差距不能只歸給其中任何一項。"
        if flow_model is not None else
        "Flow Matching 的 Euler 列要等該模型訓練完才畫得出來。"
    )
    return {
        "axis": "shared",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": inputs,
        "sampler": " + ".join(samplers),
        "caption": (
            f"V5 步數視覺掃描（種子 0，w = {profile.figures.vis_w:g}）。"
            "上半五列是基準 DDPM 權重上的 DDIM，每一列共用同一個 x_T，"
            "欄位是不同的取樣步數——η = 0 的 DDIM 是確定性的，"
            "所以這四欄是同一條軌跡的四種離散化，而不是四次獨立取樣。"
            "這是 F2 的視覺版：F2 給的是 TSTR 沿步數的曲線，這裡看影像本身從哪個步數起不再變化。"
            + flow_note
        ),
    }


def make_v10(profile: Profile, device: torch.device, smoke: bool) -> dict:
    """V10：兩個端點之間的球面內插，八欄；DDIM 一個區塊、Euler 一個區塊。"""
    model, schedule = load_baseline(profile, device, smoke)
    flow_model, _, _ = load_trained("fm_unet_pixel", profile, device, smoke)
    steps = profile.figures.vis_steps
    rows, cols = 5, 8
    shape = (rows, *pixel_shape(profile))

    pair = figure_noise("V10", (2, *shape[1:]), device)
    labels = torch.arange(rows, device=device)
    fractions = torch.linspace(0.0, 1.0, cols)

    def block(name: str, net) -> torch.Tensor:
        columns = []
        for frac in fractions:
            # 兩個區塊用**完全相同的**端點與內插分數，差別只有權重與積分器。
            x_init = slerp(pair[0], pair[1], float(frac)).unsqueeze(0).repeat(rows, 1, 1, 1)
            columns.append(
                quantised(
                    visual_sample(
                        name, net, schedule, shape, labels,
                        steps=steps, w=profile.figures.vis_w, device=device, x_init=x_init,
                    )
                ).cpu()
            )
        return torch.stack(columns, dim=1).reshape(-1, *shape[1:])

    blocks = [block("ddpm_unet_pixel", model)]
    row_labels = [f"ddim {c}" for c in range(rows)]
    inputs = [str(CHECKPOINT_DIR / "ddpm_unet_pixel_s0.pt")]
    samplers = [f"ddim{steps}"]
    if flow_model is not None:
        blocks.append(block("fm_unet_pixel", flow_model))
        row_labels += [f"euler {c}" for c in range(rows)]
        inputs.append(str(CHECKPOINT_DIR / "fm_unet_pixel_s0.pt"))
        samplers.append(f"euler{steps}")
    stacked = torch.cat(blocks)

    path = FIGURES_DIR / "interpolation.png"
    labelled_grid(
        stacked, path, rows=len(row_labels), cols=cols,
        col_labels=[f"{float(f):.2f}" for f in fractions],
        row_labels=row_labels,
        col_title=f"slerp fraction (top: DDIM-{steps} baseline | bottom: Euler-{steps} flow matching)",
        row_title="sampler and class",
    )
    return {
        "axis": "shared",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": inputs,
        "sampler": " + ".join(samplers),
        "caption": (
            f"V10 噪音內插（基準 DDPM，種子 0，DDIM-{steps}，w = {profile.figures.vis_w:g}）。"
            "兩端是兩個獨立抽出的 x_T，中間各欄是它們的球面內插；每一列用同一組 x_T、只有類別不同。"
            "用球面而不是直線內插，是因為高維高斯的質量集中在半徑 √d 的薄殼上，"
            "直線內插的中點範數會縮小約 √2 倍，落到模型訓練時沒見過的區域。"
            "影像沿著欄位連續變形而不是跳變，說明 η = 0 的 DDIM 確實把噪音連續地映到影像；"
            "祖先取樣做不出這張圖，因為它每一步都會另外注入雜訊。"
            f"兩端相差多少取決於資料集與 w：guidance 在 w = {profile.figures.vis_w:g} 下把樣本拉向類別的典型樣貌——"
            "同一件事在 V4 裡表現為 w 變大時多樣性下降。這裡用 w_main 而不是 w = 1，"
            "是為了與其餘每一張圖比較的對象一致。"
            + (
                "下半五列是 Flow Matching 權重上的 Euler，端點與內插分數與上半**完全相同**；"
                "兩個確定性映射對同一條噪音路徑各給一組影像，可以直接看出它們把"
                "噪音空間切成什麼形狀。差異同樣受 §1.2 軸向 B 的限制：目標、路徑與積分器"
                "是一起換掉的。"
                if flow_model is not None else
                "Flow Matching 的第二個區塊要等該模型訓練完才畫得出來。"
            )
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


# --------------------------------------------------------------------------------------
# 從已儲存的生成集合畫的圖（不需要 GPU，也不重新取樣）
# --------------------------------------------------------------------------------------


def evaluated_cells() -> list[dict]:
    """讀回已經評估過的格位 JSON，依 cell_id 排序。

    `figures.py` 讀 `results/` 是允許的（plan.md §4.10 規則 1）——V2 要格位清單、
    V11 要 `trts.errors`、V12 要 `memorization.nearest`。不允許的是在這裡**計算**指標。
    """
    if not CELLS_DIR.exists():
        return []
    return [read_json(path) for path in sorted(CELLS_DIR.glob("*.json"))]


def take_per_class(split, per_class: int, order=None):
    """從一個生成集合每類取前 n 張，依類別排成 (10·n, C, H, W)。

    取「前 n 張」而不是隨機抽：生成集合的順序本身就是固定的（`balanced_labels`
    依類別排序、噪音由 `gen_seed` 決定），所以固定取前幾張就已經是可重現的，
    再抽一次隨機只是多一個沒有必要的種子。
    """
    rows = []
    for c in range(10):
        index = (split.labels == c).nonzero(as_tuple=True)[0][:per_class]
        rows.append(split.images[index])
    return torch.cat(rows)


def make_v1(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V1：主格位的 10 類 × 8 張，直接取自**已儲存的生成集合**。

    刻意不重新取樣：網格必須就是評估
    真正打過分的那批影像。重新取樣會得到另一批同樣合理但沒有任何指標對應的影像，
    於是「圖上看起來不錯但分數不高」就變成無法追查的矛盾。
    """
    records = []
    for cell in evaluated_cells():
        if not is_protocol_cell(cell, profile):
            continue
        split = load_generated(cell["cell_id"])
        # 檔名帶旋鈕主值：擴散模型仍是 `samples_{model}_w2.0.png`，E 是 `tau1.0`、F 是 `psiinf`。
        path = FIGURES_DIR / f"samples_{cell['model']}_{knob_text(cell)}.png"
        save_image_grid(take_per_class(split, 8), path, nrow=8)
        knob, value = cell_knob(cell)
        records.append({
            "figure_id": "V1",
            "axis": cell["axis"],
            "file": path.relative_to(FIGURES_DIR).as_posix(),
            "inputs": [str(generated_paths(cell["cell_id"])[0])],
            "sampler": f"{cell['sampler']}{cell['steps']}",
            "caption": (
                f"V1 主格位樣本（{cell['model']}，{cell['sampler']}{cell['steps']}，"
                f"{knob} = {value:g}，種子 {cell['train_seed']}）。每列一個類別、八張。"
                "這些就是評估實際打分的那批影像，直接從已儲存的生成集合取出——"
                "重新取樣會得到另一批沒有任何指標對應的影像。"
            ),
        })
    return records


def make_v2(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V2：每個已評估格位的 10 類 × 6 張縮圖，矩陣的完整視覺紀錄。

    每個已評估格位一張，張數隨工作目錄的矩陣而定。它的用途不是好看，而是「任何一個數字看起來奇怪時，
    可以立刻看到那一格的影像長什麼樣」——表格沒辦法回答「這格為什麼 FD 特別高」。
    """
    records = []
    for cell in evaluated_cells():
        split = load_generated(cell["cell_id"])
        path = FIGURES_DIR / "cells" / f"{cell['cell_id']}.png"
        save_image_grid(take_per_class(split, 6), path, nrow=6)
        records.append({
            "figure_id": "V2",
            "axis": cell["axis"],
            "file": path.relative_to(FIGURES_DIR).as_posix(),
            "inputs": [str(generated_paths(cell["cell_id"])[0])],
            "sampler": f"{cell['sampler']}{cell['steps']}",
            "caption": (
                f"V2 格位縮圖（{cell['cell_id']}）。"
                + (
                    f"每列一個類別、六張，TSTR {cell['tstr']['accuracy']:.4f}、"
                    if cell.get("tstr") is not None
                    # 無條件的格位沒有要求的類別：十列只是版面，與類別無關。
                    else "無條件格位：十列各六張，列與類別無關（TSTR 不定義）、"
                )
                + f"FD {cell['features']['fd']:.2f}。"
            ),
        })
    return records


def make_v3(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V3：真實影像與各模型主格位上下排列，每個區塊十列、一列一個類別。

    第一個區塊是真實測試影像。把真實資料放在同一張圖裡，是因為「生成得好不好」
    這個判斷需要一個參照——單獨看生成影像，人的眼睛會對真實資料本來就有的特徵
    （MNIST 的筆畫粗細與背景雜訊、CIFAR-10 的模糊與雜亂背景）過度苛責。
    """
    real = load_split("test", device="cpu")
    blocks = [take_per_class(real, 2)]
    labels = ["真實測試影像"]

    for cell in evaluated_cells():
        if not is_protocol_cell(cell, profile):
            continue
        blocks.append(take_per_class(load_generated(cell["cell_id"]), 2))
        labels.append(f"{cell['model']} {cell['sampler']}{cell['steps']}")

    # 每個區塊是 (20, C, H, W)，依類別排；串起來後 nrow=2 讓每列兩張，所以每個區塊是十列、一列一個類別。
    path = FIGURES_DIR / "real_vs_generated.png"
    save_image_grid(torch.cat(blocks), path, nrow=2)
    return [{
        "figure_id": "V3",
        "axis": "shared",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [f"data/{profile.data.name.upper()}", "generated/"],
        "sampler": "stored",
        "caption": (
            "V3 真實對生成。由上而下依序是：" + "、".join(labels) + "。"
            "每個區塊十列、每列兩張，由上而下是類別 0 到 9。"
            "把真實影像放進同一張圖，是因為判斷「生成得好不好」需要一個參照——"
            "單獨看生成影像，人會對真實資料本來就有的特徵過度苛責。"
        ),
    }]


def failure_count_text(cell: dict, shown: int) -> str:
    """V11 圖說裡「判錯幾張」那一句。

    `trts.errors` 只留依索引排序的前 48 筆（§4.8），而生成集合依類別排序：判錯的影像一多（CIFAR-10 上是幾百到幾千張），
    留下來的就全是編號最小的幾個類別。圖說要把總數（混淆矩陣對角線以外的和）與這件事講出來，
    否則讀者會以為圖上那幾類就是全部的錯誤。
    """
    confusion = cell["trts"].get("confusion")
    total = sum(sum(row) for row in confusion) - sum(confusion[i][i] for i in range(len(confusion))) if confusion else shown
    if total > shown:
        return f"judge 判錯的影像共 {int(total)} 張，紀錄只留依索引排序的前 {shown} 張，所以圖上集中在編號最小的幾個類別；"
    return f"judge 判錯的 {shown} 張，"


def make_v11(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V11：judge 判錯的影像，每張標上「要求的類別 → judge 的判斷」。

    指標只會說「TRTS 是 0.9999」，這張圖回答「那 0.0001 長什麼樣」。
    通常那些影像本身就是模稜兩可的（寫得像 4 的 9），而那與「模型畫錯類別」
    是兩件完全不同的事，只有看圖分得出來。
    """
    records = []
    for cell in evaluated_cells():
        if not is_protocol_cell(cell, profile) or cell.get("trts") is None:
            continue
        errors = cell["trts"]["errors"]
        path = FIGURES_DIR / f"failure_gallery_{cell['model']}.png"
        split = load_generated(cell["cell_id"])

        if not errors:
            # 一張明說「沒有錯誤」的圖，而不是缺一個檔案——缺檔在 index 上看起來
            # 像是產生失敗，而「judge 一張都沒判錯」本身就是結果。
            figure, axis = plt.subplots(figsize=(5, 1.2), dpi=160)
            axis.text(0.5, 0.5, f"{cell['cell_id']}: no judge errors",
                      ha="center", va="center", fontsize=10)
            axis.axis("off")
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, bbox_inches="tight", facecolor="white")
            plt.close(figure)
        else:
            images = torch.stack([split.images[e[0]] for e in errors])
            cols = 8
            rows = (len(errors) + cols - 1) // cols
            if len(errors) < rows * cols:
                pad = torch.full((rows * cols - len(errors), *images.shape[1:]), -1.0)
                images = torch.cat([images, pad])
            labels = [f"{e[1]} to {e[2]}" for e in errors]
            labels += [""] * (rows * cols - len(errors))
            labelled_grid(
                images, path, rows=rows, cols=cols,
                col_labels=[""] * cols, row_labels=[""] * rows,
                col_title="asked to judged (" + ", ".join(labels[:len(errors)]) + ")",
            )
        records.append({
            "figure_id": "V11",
            "axis": cell["axis"],
            "file": path.relative_to(FIGURES_DIR).as_posix(),
            "inputs": [f"results/cells/{cell['cell_id']}.json"],
            "sampler": f"{cell['sampler']}{cell['steps']}",
            "caption": (
                f"V11 失敗圖廊（{cell['cell_id']}）。" + failure_count_text(cell, len(errors))
                + f"標題是「要求的類別 → judge 的判斷」。TRTS 為 {cell['trts']['accuracy']:.4f}。"
                "看圖才分得出「模型畫錯了類別」與「這張本來就模稜兩可」。"
            ),
        })
    return records


def make_v12(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V12：每個旋鈕主值、seed-0 格位裡最接近訓練集的 16 對（生成, 訓練）。

    `mem_rate` 只給一個比例，這張圖回答「那些最接近的到底有多像」。
    上排是生成影像、下排是它的最近鄰訓練影像；兩排看起來一樣就是真的近似複製，
    看起來只是同一類的另一張影像（MNIST 上是同一個數字的不同寫法）就不是。
    """
    records = []

    def at_main(c: dict) -> bool:
        knob, value = cell_knob(c)
        return value == main_knob_value(knob, profile.evaluation)

    cells = [c for c in evaluated_cells()
             if at_main(c) and c["train_seed"] == 0
             and c["memorization"].get("nearest")]
    if not cells:
        return records

    train = load_split("train", device="cpu")
    for cell in cells:
        pairs = cell["memorization"]["nearest"]
        split = load_generated(cell["cell_id"])
        top = torch.stack([split.images[p[0]] for p in pairs])
        bottom = torch.stack([train.images[p[1]] for p in pairs])
        # 上排生成、下排訓練，逐欄對齊。
        images = torch.cat([top, bottom])
        path = FIGURES_DIR / "memorization" / f"{cell['cell_id']}.png"
        labelled_grid(
            images, path, rows=2, cols=len(pairs),
            col_labels=[f"{p[2]:.2f}" for p in pairs],
            row_labels=["gen", "train"],
            col_title="L2 distance to nearest training image",
        )
        records.append({
            "figure_id": "V12",
            "axis": cell["axis"],
            "file": path.relative_to(FIGURES_DIR).as_posix(),
            "inputs": [f"results/cells/{cell['cell_id']}.json", f"data/{profile.data.name.upper()}"],
            "sampler": f"{cell['sampler']}{cell['steps']}",
            "caption": (
                f"V12 最接近訓練集的 16 對（{cell['cell_id']}）。上排是生成影像、"
                f"下排是它在 {train.images.shape[0]:,} 張訓練影像裡的最近鄰，欄標是 [0,1] 尺度的 L2 距離。"
                f"τ_mem = {cell['memorization']['tau']:.4f}，"
                f"這一格的 mem_rate = {cell['memorization']['mem_rate']:.4f}。"
                "兩排幾乎一樣才是近似複製；只是同一類的另一張影像則不是——"
                "比例本身分不出這兩種情形。"
            ),
        })
    return records


def make_v7(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V7：四個模型在同一批噪音上的樣本，一張圖說完整個單一變因設計。

    每一列是同一個 x_T 在四個模型下的結果，欄位由左到右是基準、Flow Matching、
    DiT、潛空間。三個像素空間的模型**共用同一個張量**，所以看到的差異全部來自
    「換了那一個變因」；潛空間的噪音形狀不同（MNIST 是 (4, 7, 7) 對 (1, 28, 28)），
    它用的是同一個種子抽出的另一個張量（§4.10 規則 3），caption 以實際的形狀說明這件事。

    這張圖不帶任何文字（規則 5 的第一層），所以欄位順序只能靠 caption 說明。
    需要四個模型都訓練完才畫得出來，缺任何一個就整張跳過——少一欄的版本會讓
    「第三欄是誰」變成要數的事，而那正是誤讀的來源。
    """
    order = ["ddpm_unet_pixel", "fm_unet_pixel", "ddpm_dit_pixel", "ddpm_unet_latent"]
    loaded = {}
    for name in order:
        model, schedule, wrapper = load_trained(name, profile, device, smoke)
        if model is None:
            return []
        loaded[name] = (model, schedule, wrapper)

    steps = profile.figures.vis_steps
    rows = 20  # 10 個類別 × 2 張
    labels = torch.arange(10, device=device).repeat_interleave(2)
    pixel_batch = (rows, *pixel_shape(profile))
    pixel_noise = figure_noise("V7", pixel_batch, device)

    columns = []
    for name in order:
        model, schedule, wrapper = loaded[name]
        if wrapper is None:
            x_init, shape = pixel_noise, pixel_batch
        else:
            shape = (rows, *wrapper.latent_shape)
            x_init = figure_noise("V7", shape, device)
        out = visual_sample(
            name, model, schedule, shape, labels,
            steps=steps, w=profile.figures.vis_w, device=device, x_init=x_init,
        )
        if wrapper is not None:
            out = wrapper.decode(out)
        columns.append(quantised(out).cpu())

    # 一列四張（四個模型），共 20 列。
    stacked = torch.stack(columns, dim=1).reshape(-1, *pixel_shape(profile))
    path = FIGURES_DIR / "same_noise_models.png"
    save_image_grid(stacked, path, nrow=len(order))
    latent_shape = tuple(loaded["ddpm_unet_latent"][2].latent_shape)

    return [{
        "figure_id": "V7",
        "axis": "shared",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(CHECKPOINT_DIR / f"{name}_s0.pt") for name in order],
        "sampler": f"ddim{steps} + euler{steps}",
        "caption": (
            f"V7 四個模型、同一批噪音（種子 0，w = {profile.figures.vis_w:g}）。"
            "欄位由左到右是**基準 DDPM、Flow Matching、DiT、潛空間**；"
            "每兩列一個類別，由上而下是 0 到 9。"
            f"前三個模型都在像素空間，**共用同一個 x_T**（Flow Matching 那一欄是同一個張量，"
            f"只是它位在路徑的另一端），視覺化取樣器依 §4.10 規則 3 分別是 DDIM-{steps} 與 Euler-{steps}。"
            f"潛空間的噪音形狀是 {latent_shape}，與像素的 {pixel_shape(profile)} 不同，"
            "所以它用的是**同一個種子抽出的另一個張量**，那一欄與其他三欄不是同一個起點。"
            "這張圖是整個單一變因設計的一句話總結：同一份資料、同一套訓練配方、"
            "同一組參數預算，只換一個東西，看它把同一個起點帶到哪裡。"
        ),
    }]


def snapshot_directory(model_name: str, smoke: bool) -> tuple[int, Path] | None:
    """找出**最小的**有訓練快照的種子（§4.10 的 V9）。

    為什麼是最小而不是任意一個：這張圖要能重現，而「任意一個」在不同機器上
    可能挑到不同的種子，caption 上的數字就對不起來了。caption 一定要寫出種子。
    """
    prefix = "smoke_" if smoke else ""
    for seed in (0, 1, 2):
        directory = SAMPLES_DIR / f"{prefix}{model_name}_s{seed}"
        if directory.is_dir() and any(directory.glob("epoch_*.png")):
            return seed, directory
    return None


def make_v9(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V9：訓練途中的樣本，每個模型一張，欄位是 `snapshot_epochs`。

    這張圖與其他 V 圖不同：它**不重新取樣**，而是把 `training.py` 在訓練途中寫下的
    PNG 併起來。重新取樣是做不到的——那些格子是用**當時**的 EMA 權重畫的，
    訓練完之後那些權重已經不存在了。也正因為如此，這張圖是唯一能看見「模型何時學會什麼」
    的東西：指標只有訓練結束後的一個數字。

    每個 epoch 的格子本身是 `utils.save_image_grid` 畫的 10 類 × 4 張，共用同一批
    圖用噪音（`figure|V9`），所以欄與欄之間的差異只來自權重。
    """
    records = []
    for model_name in PROTOCOL_CELLS:
        found = snapshot_directory(model_name, smoke)
        if found is None:
            continue
        seed, directory = found
        epochs = [e for e in profile.figures.snapshot_epochs
                  if (directory / f"epoch_{e}.png").exists()]
        if not epochs:
            continue

        figure, axes = plt.subplots(
            1, len(epochs), figsize=(len(epochs) * 1.45 + 0.8, 4.6), dpi=160
        )
        axes = np.atleast_1d(axes)
        for axis, epoch in zip(axes, epochs):
            # interpolation="nearest"：這些是 28 或 32 px 的原生像素，插值等於竄改內容（規則 5）。
            axis.imshow(plt.imread(directory / f"epoch_{epoch}.png"), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.set_xlabel(f"epoch {epoch}", fontsize=8)
        axes[0].set_ylabel(f"class (4 samples each), {model_name}", fontsize=8)
        figure.tight_layout()

        path = FIGURES_DIR / f"training_progress_{model_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(figure)

        # 快照的取樣器依家族：擴散是 DDIM／Euler 在 vis_w（§4.10 規則 3），VAE 是先驗在 τ_main，GAN 是一次前向在 ψ = ∞。
        family = registry.spec(model_name).family
        if family == "diffusion":
            vis = "Euler" if model_name in FLOW_MODELS else "DDIM"
            sampler_text = f"{vis.lower()}{profile.figures.vis_steps}"
            setting_text = f"w = {profile.figures.vis_w:g}，{vis}-{profile.figures.vis_steps}"
        elif family == "vae":
            sampler_text = "prior1"
            setting_text = f"先驗取樣，τ = {main_knob_value('tau', profile.evaluation):g}"
        else:
            sampler_text = "direct1"
            setting_text = "一次前向，ψ = ∞（不截斷）"
        records.append({
            "figure_id": "V9",
            "axis": model_axis(model_name),
            "file": path.relative_to(FIGURES_DIR).as_posix(),
            "inputs": [str(directory)],
            "sampler": sampler_text,
            "caption": (
                f"V9 訓練途中的樣本（{model_name}，**種子 {seed}**，{setting_text}）。"
                f"欄位是 epoch {'、'.join(str(e) for e in epochs)}，每一欄是十個類別各四張。"
                "這張圖**不是事後重新取樣的**：每個格子都是訓練當下的 EMA 權重畫的，"
                "訓練結束後那些權重已經不存在，所以它是唯一能看見「模型何時學會什麼」的東西——"
                "指標只有訓練結束時的一個數字。各欄共用同一批圖用噪音，"
                "所以欄與欄的差異全部來自權重。"
            ),
        })
    return records


def make_v8(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V8：自編碼器的重建與潛碼通道。

    這張圖回答重建閘門的數字回答不了的問題。閘門記的是「重建後的 TSTR 比真實天花板低多少」，
    但那是一個總量——它不會告訴你**丟掉的是什麼**。誤差圖會：如果誤差集中在邊緣與細紋，
    那是高頻細節的損失，對類別沒有影響；如果誤差在物體的主體或整片背景，
    那就是結構性的問題，而 TSTR 未必抓得到（分類器對輕微模糊很寬容）。

    潛碼通道逐通道做 min–max 正規化再放大：它們的尺度各不相同，
    共用一個色階的話對比最弱的那幾個會整片變灰，看不出它們在編碼什麼。

    圖說裡的通道數、潛碼的邊長與閘門的數字都讀實際的東西（`latents` 的形狀、自編碼器訓練摘要的 `gate` 區塊），
    不寫死：MNIST 是 4 個通道、7×7，CIFAR-10 主資料集是 12 個通道、8×8。
    """
    name = "smoke_ae_s0" if smoke else "ae_s0"
    path_ae = CHECKPOINT_DIR / f"{name}.pt"
    if not path_ae.exists():
        return []

    wrapper = load_latent_wrapper(path_ae, profile.ae, device)
    test = load_split("test", device=device)

    # 每個類別取第一張，順序固定所以圖可重現。
    picks = [int((test.labels == c).nonzero(as_tuple=True)[0][0]) for c in range(10)]
    originals = test.images[picks]

    with torch.no_grad():
        mu, logvar = wrapper.autoencoder.encode(originals)
        latents = Autoencoder.reparameterise(
            mu, logvar, torch.Generator(device=device).manual_seed(derive_seed("figure|V8"))
        )
        reconstruction = wrapper.autoencoder.decode(latents)

    error = (reconstruction - originals).abs()
    # 誤差用共用色階（§4.10 的 V8）：逐張正規化會讓「哪一類重建得比較差」消失。
    error_scaled = (error / error.max().clamp_min(1e-8)) * 2.0 - 1.0

    # 潛碼通道：用最近鄰放大到影像大小（MNIST 7→28、CIFAR-10 8→32），逐通道 min–max。
    # 彩色資料集要把單通道的潛碼平面複製成三通道，否則與影像疊不起來（`torch.stack` 要求同形狀）。
    image_channels, side, _ = pixel_shape(profile)
    channels = []
    for c in range(latents.shape[1]):
        plane = latents[:, c : c + 1]
        lo = plane.amin(dim=(1, 2, 3), keepdim=True)
        hi = plane.amax(dim=(1, 2, 3), keepdim=True)
        normalised = (plane - lo) / (hi - lo).clamp_min(1e-8) * 2.0 - 1.0
        upscaled = F.interpolate(normalised, size=(side, side), mode="nearest")
        channels.append(upscaled if image_channels == 1 else upscaled.repeat(1, image_channels, 1, 1))

    columns = [quantised(originals), quantised(reconstruction), error_scaled, *channels]
    stacked = torch.stack([c.cpu() for c in columns], dim=1).reshape(-1, *pixel_shape(profile))

    latent_side = latents.shape[-1]
    path = FIGURES_DIR / "ae_reconstruction.png"
    labelled_grid(
        stacked, path, rows=10, cols=len(columns),
        col_labels=["original", "recon", "|error|", *[f"z{c}" for c in range(latents.shape[1])]],
        row_labels=[str(c) for c in range(10)],
        col_title=f"autoencoder reconstruction and latent channels ({latent_side}x{latent_side}, nearest upscale)",
        row_title="class",
    )
    # 閘門的數字讀自編碼器訓練摘要的 `gate` 區塊（Phase 11 起才寫；MNIST 的摘要沒有，冒煙模式也不讀），讀不到就不報數字。
    summary_path = TRAIN_RESULTS_DIR / "ae_s0.json"
    gate = (read_json(summary_path).get("gate") or {}) if not smoke and summary_path.exists() else {}
    gap = gate.get("tstr_gap_pp")
    gate_text = (
        f"閘門記的是重建後的 TSTR {'低於' if gap >= 0 else '高於'}真實天花板 {abs(gap):.2f} pp，"
        if gap is not None else "閘門記的是重建後的 TSTR 與真實天花板的差，"
    )
    return [{
        "figure_id": "V8",
        "axis": "C",
        "file": path.relative_to(FIGURES_DIR).as_posix(),
        "inputs": [str(path_ae), f"data/{profile.data.name.upper()}"],
        "sampler": "none",
        "caption": (
            "V8 自編碼器的重建（每類一張真實測試影像）。欄位依序是原圖、重建、絕對誤差（共用色階）、"
            f"以及 {latents.shape[1]} 個潛碼通道（{latent_side}×{latent_side}，最近鄰放大，逐通道 min–max）。"
            "重建走的是**後驗取樣**而不是均值，與取樣時解碼器實際會拿到的東西一致。"
            "這張圖回答閘門的數字回答不了的問題：" + gate_text +
            "但那是總量，看不出丟掉的是什麼。誤差集中在邊緣與細紋代表只丟了高頻細節，"
            "而誤差若出現在物體的主體或大片背景，那是結構性的損失——分類器對輕微模糊很寬容，未必抓得到。"
            "各通道逐通道正規化，是因為它們的尺度不同；共用色階會讓對比弱的那幾個整片變灰。"
        ),
    }]


# figure id → (產生函式, 需要的輸入的說明)
def make_v13(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V13：分支交換的樣本（Phase 17，plan.md §4.10）。每個 w、每個骨幹取種子 0 當條件網路，
    把它的純格位、對照（無條件分支換成同骨幹的下一個種子）與跨骨幹的交換（換成另一個骨幹的下一個種子）並排。

    三者用的是同一批初始雜訊（交換集合以條件網路的 `gen_seed` 生成），所以同一列的影像只差在無條件分支來自哪個網路。
    全部取自已存的集合，不取樣；缺的集合（對照沒通過有效性規則的 w 不跑跨骨幹）那一欄就不畫。
    """
    root = generated_root(smoke) / "phase17"
    columns: list[tuple[str, torch.Tensor]] = []
    inputs: list[str] = []
    short = {"unet": "U", "dit": "D"}
    for w in guidance_branches.SWAP_WS:
        for backbone in guidance_branches.BACKBONES:
            sets = [s for s in guidance_branches.swap_sets() if (s.cond, s.cond_seed, s.w) == (backbone, 0, w)]
            reference = generated_paths(sets[0].reference_cell)[0]
            # 欄名分兩行（上面是分支的來源、下面是 w）：十二欄並排時寫成一行會連在一起
            weight = f"w={w:g}"
            sources = [("\n".join((short[backbone], weight)), sets[0].reference_cell, None, reference)]
            sources += [("\n".join((f"{short[s.cond]}|{short[s.uncond]}'", weight)), s.set_id, root,
                         generated_paths(s.set_id, root=root)[0]) for s in sets]
            if not all(path.exists() for *_, path in sources[:2]):
                continue  # 沒有純格位或沒有對照，這一組就沒有可比的東西
            for label, name, where, path in sources:
                if path.exists():
                    split = load_generated(name) if where is None else load_generated(name, root=where)
                    columns.append((label, take_per_class(split, 1)))
                    inputs.append(str(path))
    if not columns:
        return []
    # (類別, 欄) 的順序：一列一個類別
    grid = torch.stack([images for _, images in columns], dim=1).reshape(-1, *columns[0][1].shape[1:])
    path = labelled_grid(
        grid, FIGURES_DIR / "branch_swap.png", rows=10, cols=len(columns),
        col_labels=[label for label, _ in columns], row_labels=[str(c) for c in range(10)],
        col_title="cond | uncond' (U = U-Net, D = DiT; ' = the next seed)", row_title="class",
    )
    return [{
        "figure_id": "V13", "axis": "shared", "file": path.relative_to(FIGURES_DIR).as_posix(), "inputs": inputs,
        "sampler": f"{guidance_branches.SWAP_SAMPLER}{guidance_branches.SWAP_STEPS}",
        "caption": (
            "V13 分支交換的樣本。每列一個類別。欄名的第一行是分支的來源：「U」「D」是純 U-Net、純 DiT 的格位（種子 0），「U|U'」是條件分支用 U-Net 種子 0、"
            "無條件分支用 U-Net 的下一個種子（對照），「U|D'」是無條件分支換成 DiT 的下一個種子（跨骨幹），DiT 那三欄同理；"
            "第二行是引導權重 w。同一個 w、同一個條件骨幹的三欄從同一批初始雜訊出發，影像的差別只來自無條件分支換成了哪個網路。"
            "沒有畫出來的欄是那個 w 的對照沒有通過有效性規則、跨骨幹的集合因此沒有跑。"
        ),
    }]


def make_v14(profile: Profile, device: torch.device, smoke: bool) -> list[dict]:
    """V14：移植與時間窗的樣本（Phase 18，plan.md §4.10）。每個骨幹取種子 0 當條件網路，把它在 w = 1 與主值的純格位、
    移植的對照、跨骨幹的移植、兩個時間窗並排。

    一個骨幹的六欄用的是同一批初始雜訊（每一組都以條件網路的 `gen_seed` 生成），所以同一列的影像只差在引導向量來自哪個網路、
    開在取樣的哪一段。全部取自已存的集合，不取樣；缺的集合（對照沒通過有效性規則時不跑跨骨幹的移植）那一欄就不畫，
    一個骨幹連一組 Phase 18 的集合都沒有時整組不畫。
    """
    root = generated_root(smoke) / "phase18"
    w = float(profile.evaluation.w_main)
    weight = f"w={w:g}"
    short = {"unet": "U", "dit": "D"}
    columns: list[tuple[str, torch.Tensor]] = []
    inputs: list[str] = []
    for backbone in guidance_branches.BACKBONES:
        transplants = [s for s in guidance_vector.transplant_sets(w) if (s.base, s.base_seed) == (backbone, 0)]
        windows = [s for s in guidance_vector.window_sets(w) if (s.base, s.base_seed) == (backbone, 0)]
        # 欄名分兩行（上面是來源、下面是 w）：十二欄並排時寫成一行會連在一起
        pure = [("\n".join((short[backbone], "w=1")), transplants[0].origin_cell, None),
                ("\n".join((short[backbone], weight)), transplants[0].reference_cell, None)]
        added = [("\n".join((f"{short[s.base]}+g{short[s.guide]}'", weight)), s.set_id, root) for s in transplants]
        added += [("\n".join((f"{short[s.base]} {s.window}", weight)), s.set_id, root) for s in windows]

        def path_of(name: str, where) -> Path:  # noqa: ANN001
            return generated_paths(name)[0] if where is None else generated_paths(name, root=where)[0]

        if not all(path_of(name, where).exists() for _, name, where in pure):
            continue  # 沒有純格位就沒有可比的東西
        if not any(path_of(name, where).exists() for _, name, where in added):
            continue
        for label, name, where in pure + added:
            path = path_of(name, where)
            if path.exists():
                split = load_generated(name) if where is None else load_generated(name, root=where)
                columns.append((label, take_per_class(split, 1)))
                inputs.append(str(path))
    if not columns:
        return []
    # (類別, 欄) 的順序：一列一個類別
    grid = torch.stack([images for _, images in columns], dim=1).reshape(-1, *columns[0][1].shape[1:])
    path = labelled_grid(
        grid, FIGURES_DIR / "guidance_transplant.png", rows=10, cols=len(columns),
        col_labels=[label for label, _ in columns], row_labels=[str(c) for c in range(10)],
        col_title="conditional prediction + guidance vector (U = U-Net, D = DiT; ' = the next seed); first / last = guidance on that half only",
        row_title="class",
    )
    return [{
        "figure_id": "V14", "axis": "shared", "file": path.relative_to(FIGURES_DIR).as_posix(), "inputs": inputs,
        "sampler": f"{guidance_vector.SAMPLER}{guidance_vector.STEPS}",
        "caption": (
            "V14 移植與時間窗的樣本。每列一個類別，每個骨幹六欄，條件網路是種子 0。欄名的第一行：「U」「D」是那個網路自己的格位"
            "（左邊 w = 1，沒有引導；右邊是主值）；「U+gU'」是條件預測用 U-Net、引導向量用 U-Net 的下一個種子（對照），"
            "「U+gD'」是引導向量換成 DiT 的下一個種子（跨骨幹的移植），DiT 那一組同理；「first」「last」是那個網路自己取樣、"
            "只在 50 步的前 25 步或後 25 步開引導。第二行是引導權重 w。同一個骨幹的六欄從同一批初始雜訊出發，"
            "影像的差別只來自引導向量是誰的、開在哪一段。沒有畫出來的欄是那一組沒有跑（對照沒有通過有效性規則時不跑跨骨幹的移植）。"
        ),
    }]


REGISTRY = {
    "V4": (make_v4, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V6": (make_v6, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V10": (make_v10, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V1": (make_v1, "generated/ 的主格位"),
    "V2": (make_v2, "generated/ 的每個已評估格位"),
    "V3": (make_v3, "generated/ 與真實測試集"),
    "V11": (make_v11, "results/cells/ 的 trts.errors"),
    "V5": (make_v5, "checkpoints/ddpm_unet_pixel_s0.pt"),
    "V7": (make_v7, "四個模型的 checkpoint"),
    "V8": (make_v8, "checkpoints/ae_s0.pt"),
    "V9": (make_v9, "samples/{model}_s{seed}/ 的訓練快照"),
    "V12": (make_v12, "results/cells/ 的 memorization.nearest"),
    "V13": (make_v13, "generated/phase17/ 的交換集合"),
    "V14": (make_v14, "generated/phase18/ 的移植與時間窗集合"),
}

# Phase 17 與 18：只屬於主資料集目錄的圖。其他目錄的 log 裡不該多出空的 V13、V14。
PRIMARY_ONLY_FIGURES = ["V13", "V14"]


# Phase 11：CIFAR-10 先導的目錄裡只畫 V2（plan.md §4.10）。其他 V 圖的輸入（MNIST 的四個 checkpoint、V9 的快照、
# V11／V12 的主格位）在先導裡要不是不存在，就是不在先導要回答的問題裡。
PILOT_FIGURES = ["V2"]


def figure_ids(only: str | None) -> list[str]:
    """這次要畫的圖：CIFAR-10 的**先導**目錄只有 `PILOT_FIGURES`；主資料集目錄是 `REGISTRY` 的全部；
    倉庫根目錄與 `cifar10_b2` 研究目錄是 `REGISTRY` 去掉 `PRIMARY_ONLY_FIGURES`（V13、V14）。`--only` 只能挑其中一張。
    研究目錄要完整的 V 系列，因為它有三個種子與整條 w 曲線。"""
    marker = run_marker()
    pilot = marker.dataset == "cifar10" and marker.study == "pilot"
    primary = marker.dataset == "cifar10" and marker.study == "primary"
    available = PILOT_FIGURES if pilot else [name for name in REGISTRY if primary or name not in PRIMARY_ONLY_FIGURES]
    requested = [only] if only else list(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise SystemExit(f"未知的圖 {unknown}；本階段有 {available}")
    return requested


def main() -> int:
    setup_runtime()
    parser = argparse.ArgumentParser(description="產生 V 系列的圖（plan.md §4.10 的 V 系列）")
    parser.add_argument("--only", default=None, help="只重畫一張，例如 --only V4")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        use_smoke_outputs()

    profile = get_profile(args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    requested = figure_ids(args.only)

    print("=== 設定 ===")
    print(f"argv    : {' '.join(sys.argv)}")
    print(f"profile : {profile.name}")
    print(f"device  : {device}")
    print(f"figures : {requested}")
    print(f"output  : {FIGURES_DIR}")

    # 逐張更新而不是整份覆寫：--only 重畫一張時，其餘的紀錄必須留著。
    log = read_json(LOG_PATH) if LOG_PATH.exists() else {}
    log.setdefault("figures", {})

    print("\n=== 產生 ===")
    for name in requested:
        producer, needs = REGISTRY[name]
        start = time.perf_counter()
        produced = producer(profile, device, args.smoke)
        seconds = time.perf_counter() - start
        # V2 每格一張、V12 每個主格位一張，所以 producer 可以回傳多筆；
        # 單張的就包成一筆的清單，log 的形狀對每個 id 都一致。
        records = produced if isinstance(produced, list) else [produced]
        for record in records:
            record.setdefault("figure_id", name)
            record.update(
                {
                    "seed_key": f"figure|{name}",
                    "seed": derive_seed(f"figure|{name}"),
                    "seconds": seconds / max(len(records), 1),
                    "profile": profile.name,
                    "git_commit": git_commit(),
                    "requires": needs,
                }
            )
        log["figures"][name] = records
        if not records:
            print(f"{name:4s} 沒有可用的輸入，略過")
        else:
            print(f"{name:4s} {len(records)} 張，{seconds:.1f} 秒  例如 {records[0]['file']}")

    log["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # figures/ 底下是衍生檔，允許覆寫（plan.md §4.10 規則 7）。
    write_json(LOG_PATH, log, overwrite=True)
    print(f"\n已寫入 {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
