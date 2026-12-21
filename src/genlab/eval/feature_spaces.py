# 穩健性的特徵空間（plan.md §4.7 第 6 項，Phase 9）：協定 judge 以外的四個空間，以及重打分共用的指標計算。
"""FD、PRDC 與 TRTS 都活在 judge 的 256 維特徵空間裡（§4.7 第 3 項）。v1.0 的軸向次序與 Phase 8 的三個
「意外結果」都是在那一個空間裡讀出來的，所以 Phase 9 問：換一個空間，這些次序還在不在？

五個空間。`judge` 是協定本身，重打分它是為了證明這裡算的與 `evaluate.py` 是同一件事：

- `judge_s1`：judge 的架構與配方，只換種子——同一份配方再訓練一次，空間會動多少；
- `judge_f64`：judge 的配方與種子，只把特徵層改成 64 維——特徵維度本身的影響；
- `ae_s1`：`train_ae.py --train-seed 1` 的自編碼器，編碼器的後驗均值攤平（MNIST 是 4·7·7 = 196 維）。軸向 C 與 C-link
  是經 `ae_s0` 的解碼器產生影像的，在 `ae_s0` 的空間裡量它們等於讓考生自己出題，所以這裡用另一個種子；
- `pixel_pca`：真實訓練集像素的前 128 個主成分，不經任何學習。density 在這裡是否仍然獎勵模糊，
  是判斷「VAE 的 density 次序是 judge 的性質」的關鍵對照。

每個空間都是一個有 `embed(x)` 的 `nn.Module`，所以 `nn.classifier.embed` 與 `report.feature_metrics` 原樣
適用於任何一個空間；三個分類器空間另外有 `forward`，TRTS 用得到。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn

from genlab.config import ClassifierConfig, Profile
from genlab.eval.feature_metrics import feature_stats, frechet_distance, prdc_per_class
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.classifier import embed
from genlab.training import CHECKPOINT_DIR
from genlab.utils import derive_seed

PROTOCOL_SPACE = "judge"
ROBUST_SPACES = ("judge", "judge_s1", "judge_f64", "ae_s1", "pixel_pca")

# 定義四個穩健性空間的值是 Phase 9 的 protocol constant（§4.9），只有作者能改。
JUDGE_S1_SEED_KEY = "robust|judge_s1"
JUDGE_F64_FEATURE_DIM = 64
PIXEL_PCA_COMPONENTS = 128
# 協定 judge 的重打分對 cell JSON 的容差（§4.7 第 6 項）。預期逐位元相同；容差只吸收 TF32 與
# 不強制決定性的 cuDNN 在不同行程之間可能選到不同演算法的差別（§2.3 第 3 條）。
AGREEMENT_FD_RELATIVE = 1e-4
AGREEMENT_ABSOLUTE = 1e-3


@dataclass(frozen=True)
class SpaceSpec:
    """一個特徵空間：名字、種類（`classifier`／`encoder`／`pca`）與 `checkpoints/` 下的檔名。"""

    name: str
    kind: str
    checkpoint: str

    @property
    def is_classifier(self) -> bool:
        return self.kind == "classifier"


SPACE_SPECS: dict[str, SpaceSpec] = {
    "judge": SpaceSpec("judge", "classifier", "judge.pt"),
    "judge_s1": SpaceSpec("judge_s1", "classifier", "judge_s1.pt"),
    "judge_f64": SpaceSpec("judge_f64", "classifier", "judge_f64.pt"),
    "ae_s1": SpaceSpec("ae_s1", "encoder", "ae_s1.pt"),
    "pixel_pca": SpaceSpec("pixel_pca", "pca", "pixel_pca.pt"),
}


def space_spec(name: str) -> SpaceSpec:
    if name not in SPACE_SPECS:
        raise ValueError(f"未知的特徵空間 {name!r}；§4.7 第 6 項定義的是 {ROBUST_SPACES}")
    return SPACE_SPECS[name]


def checkpoint_path(name: str, checkpoint_dir: Path | None = None) -> Path:
    return (checkpoint_dir if checkpoint_dir is not None else CHECKPOINT_DIR) / space_spec(name).checkpoint


def judge_seed(name: str, profile: Profile) -> int:
    """分類器空間的訓練種子：`judge_s1` 由種子鍵推導（§2.3 第 2 條），`judge` 與 `judge_f64` 用協定的 12345。"""
    if name == "judge_s1":
        return derive_seed(JUDGE_S1_SEED_KEY)
    if name in ("judge", "judge_f64"):
        return profile.judge.seed
    raise ValueError(f"{name!r} 不是分類器空間")


def classifier_config(name: str, profile: Profile) -> ClassifierConfig:
    """分類器空間的架構：`judge_f64` 只把 `feature_dim` 改成 64，其餘與 judge 相同。"""
    if name == "judge_f64":
        return replace(profile.classifier, feature_dim=JUDGE_F64_FEATURE_DIM)
    if name in ("judge", "judge_s1"):
        return profile.classifier
    raise ValueError(f"{name!r} 不是分類器空間")


class EncoderSpace(nn.Module):
    """自編碼器編碼器的後驗均值，攤平成 (N, z_ch·s·s)，s 是影像邊長的四分之一（MNIST 7）。

    取均值而不是後驗樣本：特徵空間必須是決定性的，同一批影像重算要得到同一個 FD——judge 取 dropout 之前的
    特徵也是同一個理由。不乘 `scale_factor`：FD 與 PRDC 只在同一個空間之內比，整體縮放不改變任何次序。
    """

    def __init__(self, autoencoder: Autoencoder) -> None:
        super().__init__()
        self.autoencoder = autoencoder
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad_(False)

    def embed(self, x: Tensor) -> Tensor:
        mu, _ = self.autoencoder.encode(x)
        return mu.flatten(1)


class PixelPCASpace(nn.Module):
    """像素（[-1, 1] 攤平，MNIST 是 784 維）減去訓練集均值後投影到前 k 個主成分上，全程 float64。"""

    def __init__(self, mean: Tensor, components: Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.detach().to(torch.float64))
        self.register_buffer("components", components.detach().to(torch.float64))

    def embed(self, x: Tensor) -> Tensor:
        flat = x.flatten(1).to(torch.float64)
        return (flat - self.mean) @ self.components.T


@torch.no_grad()
def fit_pixel_pca(images: Tensor, n_components: int = PIXEL_PCA_COMPONENTS) -> dict:
    """真實訓練集像素的主成分：float64 的無偏共變異、`torch.linalg.eigh`、取最大的 k 個特徵值。

    `eigh` 給的特徵向量正負號是任意的。FD 與 PRDC 對座標軸翻號不變，但為了讓同一份資料在不同裝置上
    得到逐位元相同的投影，每個成分都翻成「絕對值最大的那個分量是正的」。
    """
    flat = images.flatten(1).to(torch.float64)
    if not 0 < n_components <= flat.shape[1]:
        raise ValueError(f"主成分數必須在 1 到 {flat.shape[1]} 之間，收到 {n_components}")
    mean = flat.mean(dim=0)
    centered = flat - mean
    covariance = centered.T @ centered / (flat.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)[:n_components]
    components = eigenvectors[:, order].T.contiguous()
    peaks = components.gather(1, components.abs().argmax(dim=1, keepdim=True))
    components = components * torch.where(peaks < 0, -1.0, 1.0).to(components.dtype)
    total = float(eigenvalues.clamp_min(0.0).sum())
    kept = float(eigenvalues[order].clamp_min(0.0).sum())
    return {
        "mean": mean,
        "components": components,
        "n_components": int(n_components),
        "explained_variance_ratio": kept / total if total > 0 else None,
    }


def load_space(
    name: str, profile: Profile, device: torch.device | str, checkpoint_dir: Path | None = None
) -> nn.Module:
    """依名字載入一個特徵空間，一律在 eval 模式（BatchNorm 用儲存的統計量，特徵才是決定性的）。"""
    from genlab.diffusion.latent import load_latent_wrapper
    from genlab.eval.classifier_metrics import load_judge

    spec = space_spec(name)
    path = checkpoint_path(name, checkpoint_dir)
    if not path.exists():
        hint = "scripts/train_ae.py --train-seed 1" if spec.kind == "encoder" else "scripts/reference.py --robust-spaces"
        if name == PROTOCOL_SPACE:
            hint = "scripts/reference.py --judge"
        raise FileNotFoundError(f"缺少 {path}；請先跑 {hint}")
    if spec.kind == "classifier":
        return load_judge(classifier_config(name, profile), path, device)
    if spec.kind == "encoder":
        wrapper = load_latent_wrapper(path, profile.ae, device)
        return EncoderSpace(wrapper.autoencoder).eval()
    payload = torch.load(path, map_location=device, weights_only=False)
    return PixelPCASpace(payload["mean"], payload["components"]).to(device).eval()


def file_sha256(path: Path | str) -> str:
    """checkpoint 的 SHA-256。穩健性紀錄帶著它：重訓過的空間與舊紀錄對不上時看得出來。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def space_features(space: nn.Module, images: Tensor, batch_size: int = 512) -> Tensor:
    """分批抽特徵；就是 `nn.classifier.embed`，任何有 `embed` 的空間都適用。"""
    return embed(space, images, batch_size)


@torch.no_grad()
def feature_block(
    gen_features: Tensor,
    gen_labels: Tensor,
    real_features: Tensor,
    real_labels: Tensor,
    real_stats: tuple[Tensor, Tensor],
    *,
    ridge: float,
    k: int,
    labels_source: str,
) -> dict:
    """與 `report.feature_metrics` 相同的 FD 與逐類 PRDC；真實測試集的特徵與統計量由呼叫端算好傳進來。

    一個空間要重打分兩百多組集合，真實測試集的 10,000 張在同一個空間裡永遠是同一組特徵，每組都重抽是白費。
    FD 的第一個參數仍是參考分布（真實資料），與 §4.7 第 3 項一致。
    """
    mu_gen, sigma_gen = feature_stats(gen_features, ridge=ridge)
    prdc = prdc_per_class(gen_features, gen_labels, real_features, real_labels, k=k)
    prdc["labels_source"] = labels_source
    return {"fd": frechet_distance(real_stats[0], real_stats[1], mu_gen, sigma_gen), "prdc": prdc}


def agreement(record: dict, cell: dict) -> dict:
    """協定 judge 的重打分對 cell JSON 的偏差（§4.7 第 6 項）：FD 相對、PRDC 四個純量與 TRTS 絕對。"""
    fd_old = cell["features"]["fd"]
    fd_relative = abs(record["features"]["fd"] - fd_old) / max(abs(fd_old), 1e-12)
    prdc_absolute = max(
        abs(record["features"]["prdc"][name] - cell["features"]["prdc"][name])
        for name in ("precision", "recall", "density", "coverage")
    )
    new_trts = (record.get("trts") or {}).get("accuracy")
    old_trts = (cell.get("trts") or {}).get("accuracy")
    trts_absolute = abs(new_trts - old_trts) if new_trts is not None and old_trts is not None else 0.0
    trts_consistent = (new_trts is None) == (old_trts is None)
    return {
        "fd_relative": fd_relative,
        "prdc_absolute": prdc_absolute,
        "trts_absolute": trts_absolute,
        "passed": trts_consistent
        and fd_relative <= AGREEMENT_FD_RELATIVE
        and prdc_absolute <= AGREEMENT_ABSOLUTE
        and trts_absolute <= AGREEMENT_ABSOLUTE,
    }


__all__ = [
    "AGREEMENT_ABSOLUTE",
    "AGREEMENT_FD_RELATIVE",
    "EncoderSpace",
    "JUDGE_F64_FEATURE_DIM",
    "JUDGE_S1_SEED_KEY",
    "PIXEL_PCA_COMPONENTS",
    "PROTOCOL_SPACE",
    "PixelPCASpace",
    "ROBUST_SPACES",
    "SPACE_SPECS",
    "SpaceSpec",
    "agreement",
    "checkpoint_path",
    "classifier_config",
    "feature_block",
    "file_sha256",
    "fit_pixel_pca",
    "judge_seed",
    "load_space",
    "space_features",
    "space_spec",
]
