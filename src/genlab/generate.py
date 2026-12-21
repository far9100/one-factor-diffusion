# 產生一個 cell 的生成集合：uint8 影像檔加上一份 sidecar JSON（plan.md §3.3、§4.6）。
"""生成與儲存。

這裡是 clamp 與 uint8 量化**唯一**發生的地方（§4.6）。取樣器不碰這兩件事，
因為對潛空間取樣器而言，它的輸出是潛碼而不是像素：`scale_factor` 讓潛碼接近
單位變異，clamp 到 [-1, 1] 會截斷掉 P(|Z| > 1) = 31.7% 的座標，
解碼器拿到被截斷的碼，軸向 C 就會「看起來就是比較差」，而任何可辨識性檢查都抓不到。

所以流程固定是：取樣器在自己的空間裡跑完 → `to_pixels`（像素的擴散模型與 F 是恆等、
潛空間模型是 unscale + decode、輸出在 [0, 1] 的 E 與 F0 是映到 [-1, 1] 的 `unit_to_signed`）→ clamp 與量化。

生成時間只量取樣器那一段（§4.6）：載入模型、配置記憶體、寫檔都不算，
否則不同 cell 的時間會受到與模型本身無關的因素干擾。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import torch
from torch import Tensor

from genlab.data import Split, from_uint8, to_uint8
from genlab.utils import ClipStats, git_commit, read_json, to_plain, write_json


GENERATED_DIR = Path("generated")


class SamplerFn(Protocol):
    """取樣器的統一介面。

    `shape` 必須明確傳入：取樣器不知道自己在像素還是潛空間，無法自行推斷
    要抽多大的初始雜訊。
    """

    def __call__(
        self,
        *,
        shape: tuple[int, ...],
        labels: Tensor,
        w: float,
        generator: torch.Generator,
        device: torch.device | str,
    ) -> Tensor: ...


def balanced_labels(n_per_class: int, device: torch.device | str = "cpu") -> Tensor:
    """每類 n 張、依類別排序的標籤。

    刻意不打散：生成集合的順序固定，`sample.py` 的網格才能穩定地取到每個類別，
    而重跑同一個 cell 也會逐位元得到同一批影像。
    """
    return torch.arange(10, dtype=torch.int64, device=device).repeat_interleave(n_per_class)


@torch.no_grad()
def generate_set(
    sampler: SamplerFn,
    *,
    sample_shape: tuple[int, ...],
    n_per_class: int,
    batch_size: int,
    gen_seed: int,
    w: float,
    device: torch.device | str,
    to_pixels: Callable[[Tensor], Tensor] | None = None,
    on_batch: Callable[[int, int, float], None] | None = None,
) -> tuple[Tensor, Tensor, dict]:
    """產生一整個生成集合，回傳 (uint8 影像, 標籤, generation 區塊)。

    `sample_shape` 是**單張**樣本的形狀（MNIST 的像素是 (1, 28, 28)、潛空間是 (4, 7, 7)；CIFAR-10 主資料集是 (3, 32, 32) 與 (12, 8, 8)）。
    整批的形狀由這裡補上批次維。

    generation 區塊（plan.md §4.8）記下量化前的截斷統計與峰值顯存。統計必須在
    **clamp 前的像素張量**上取——也就是 `to_pixels`（軸向 C 是 unscale 加 decode）之後、
    `to_uint8` 之前。取在潛碼上會量到與影像無關的東西，取在 uint8 之後則已經量不到了。

    `on_batch(done, total, seconds)` 是可選的進度回呼。這一層不自己印東西——
    測試與冒煙都會呼叫它，噪音會蓋掉真正的失敗訊息；由呼叫端決定要不要印。
    軸向 D 的 ancestral-1000 要跑一個多小時，沒有它就完全看不出進度。
    """
    import time

    device = torch.device(device)
    labels = balanced_labels(n_per_class, device)
    generator = torch.Generator(device=device).manual_seed(int(gen_seed))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    chunks: list[Tensor] = []
    stats = ClipStats()
    seconds = 0.0

    for start in range(0, labels.shape[0], batch_size):
        chunk_labels = labels[start : start + batch_size]
        shape = (chunk_labels.shape[0], *sample_shape)

        # 前後各 synchronize 一次：CUDA 核心是非同步啟動的，不同步的話碼錶量到的只是送出工作的時間。
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        samples = sampler(shape=shape, labels=chunk_labels, w=w, generator=generator, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0

        pixels = samples if to_pixels is None else to_pixels(samples)
        stats.update(pixels)
        chunks.append(to_uint8(pixels).cpu())
        if on_batch is not None:
            on_batch(start + chunk_labels.shape[0], int(labels.shape[0]), seconds)

    generation = {
        "generation_seconds": seconds,
        "generation_seconds_per_image": seconds / max(int(labels.shape[0]), 1),
        "generation_batch": int(batch_size),
        **stats.as_dict(),
        "peak_vram_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
    }
    return torch.cat(chunks), labels.cpu(), generation


def generated_root(smoke: bool) -> Path:
    """冒煙模式的生成集合存到子目錄，不能與正式的混在一起。

    冒煙 profile 的 `step_grid` 是 (10,)，所以它產生的 cell id 正好是
    `ddpm_unet_pixel-ddim10-w2.0-s0` 與 `fm_unet_pixel-euler10-w2.0-s0`——
    兩個都是真實的矩陣格位。共用一個目錄的話，隨手一次 `--smoke` 會把 10,000 張
    正式影像換成 100 張，而且**不會有任何錯誤訊息**：結果 JSON 受保護（smoke 不寫），
    所以表格仍然正確，只有 V1／V2／V12 會安靜地改用那 100 張。

    放在這裡而不是某一支腳本裡：`evaluate.py` 要用它決定寫到哪，
    `run_matrix.py` 要用它決定去哪裡看有沒有生成集合，兩邊必須是同一個答案。
    """
    return GENERATED_DIR / "smoke" if smoke else GENERATED_DIR


def generated_paths(cell_id: str, root: Path | str = GENERATED_DIR) -> tuple[Path, Path]:
    root = Path(root)
    return root / f"{cell_id}.pt", root / f"{cell_id}.json"


def save_generated(
    cell_id: str,
    images: Tensor,
    labels: Tensor,
    *,
    metadata: dict,
    generation: dict,
    root: Path | str = GENERATED_DIR,
    extra: dict | None = None,
) -> tuple[Path, Path]:
    """存下生成集合與它的 sidecar。

    sidecar 記下 `git_commit`：重算一個 cell 的最常見理由，正是取樣器、排程索引或
    guidance 組合被修好了。§2.4 第 3 條要求連影像一起刪除，而這個欄位是第二道防線——
    只刪了 JSON 卻留著舊影像時，執行器能看出這批影像是舊程式產生的（§2.3 第 1 條）。

    `extra` 是自由欄位（旋鈕、是否條件生成、事後密度的擬合紀錄），
    只進 sidecar（不入版控），不進 cell JSON 的 schema。
    """
    if images.dtype != torch.uint8:
        raise TypeError(f"生成集合必須以 uint8 儲存，收到 {images.dtype}")
    if images.shape[0] != labels.shape[0]:
        raise ValueError("影像與標籤數量不符")

    pt_path, json_path = generated_paths(cell_id, root)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "labels": labels}, pt_path)

    payload = {
        "cell_id": cell_id,
        "count": int(images.shape[0]),
        "per_class": torch.bincount(labels, minlength=10).tolist(),
        "generation": to_plain(generation),
        "git_commit": git_commit(),
        "metadata": to_plain(metadata),
    }
    if extra:
        payload.update(to_plain(extra))
    write_json(json_path, payload, overwrite=True)
    return pt_path, json_path


def load_generated(cell_id: str, root: Path | str = GENERATED_DIR) -> Split:
    """讀回生成集合，並走與真實資料完全相同的 uint8 → [-1, 1] 路徑。"""
    pt_path, _ = generated_paths(cell_id, root)
    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    images = payload["images"]
    return Split(images=from_uint8(images), labels=payload["labels"])


def generated_is_stale(cell_id: str, root: Path | str = GENERATED_DIR) -> bool:
    """sidecar 記的 commit 與目前不同時，視為過期（§2.4 第 3 條的第二道防線）。"""
    _, json_path = generated_paths(cell_id, root)
    if not json_path.exists():
        return True
    recorded = read_json(json_path).get("git_commit")
    return recorded != git_commit()


__all__ = [
    "GENERATED_DIR",
    "generated_root",
    "SamplerFn",
    "balanced_labels",
    "generate_set",
    "generated_is_stale",
    "generated_paths",
    "load_generated",
    "save_generated",
]
