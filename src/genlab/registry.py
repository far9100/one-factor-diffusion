# 模型登錄表（plan.md §3.2、§4.8）：每個模型怎麼建、從哪個 checkpoint 載、在哪個空間取樣、用哪個取樣器、怎麼變成像素。
"""腳本問「這個模型是什麼」的唯一地方。

Phase 7 之前，`train.py`、`evaluate.py`、`run_matrix.py`、`figures.py`、`model_report.py`、
`sample.py` 各自用 `if model == "ddpm_dit_pixel"` 之類的分支決定建哪個網路、要不要自編碼器、
走哪個取樣器——四個模型還撐得住，Phase 8 再加四個家族與二十幾個變體就撐不住了：
每加一個模型要改六個地方，漏一個就是一支腳本安靜地把 VAE 當成 U-Net 建起來。

這份表把那些分支收成一個 `ModelSpec`：家族、目標、空間、建構函式、checkpoint 的命名、
取樣形狀、像素轉換（§4.6 的 `to_pixels`）、允許的取樣器、旋鈕、協定取樣器與視覺化取樣器。
變體（§6 的消融）由 `matrix.VARIANTS` 對回基底模型，`config_for` 把它覆寫的那一個欄位
套進 profile，所以變體的 cell JSON 的 `metadata.config` 就是它實際跑的設定。

`matrix.py` 不匯入這個模組（`eval/report.py` 匯入 `matrix`，反向匯入會成環）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from genlab.baselines.density import fit_class_gaussian, fit_class_gmm, posterior_means
from genlab.baselines.samplers import density_sampler, direct_sampler, prior_sampler, unit_to_signed
from genlab.baselines.vae import negative_elbo_loss_fn, prepare_inputs
from genlab.config import LATENT_DIT_PATCH_SIZE, DiTConfig, Profile, dataset_name, replace
from genlab.data import Split
from genlab.diffusion.cfg import drop_labels
from genlab.diffusion.ddim import ddim_midpoint_sample, ddim_sample, flow_grid_timesteps
from genlab.diffusion.ddpm import ancestral_sample, ddpm_loss
from genlab.diffusion.flow import euler_sample, flow_loss, heun_sample, midpoint_sample
from genlab.diffusion.latent import LatentWrapper, latent_loss_fn, load_latent_wrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.efficiency import count_gflops, forward_gflops, parameter_count
from genlab.matrix import (
    ALL_VARIANTS,
    COMBINATION_MODELS,
    DIFFUSION_SAMPLERS,
    MODELS,
    ONE_SHOT_SAMPLERS,
    PILOT_VARIANTS,
    PRIMARY_VARIANTS,
    VARIANTS,
    Cell,
    base_model,
    fit_seed,
    known_models,
)
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from genlab.training import CHECKPOINT_DIR, LossFn, load_ema_model
from genlab.utils import ABLATION_TRAIN_DIR, TRAIN_RESULTS_DIR, derive_seed


@dataclass(frozen=True)
class ModelSpec:
    """一個模型的靜態描述。

    `family`：diffusion／vae／gan／ae_prior。`objective`：擴散的 eps 或 velocity，其他為 None。
    `space`：pixel 或 latent。`checkpoint_stem` 與 `checkpoint_seed`：checkpoint 是
    `{prefix}{stem}_s{seed}.pt`，seed 預設跟著 train_seed，`ae_prior_latent` 固定 0
    （三個種子共用 `ae_s0.pt`，§4.8）。`pixel_transform`：取樣器輸出到像素的那一步——
    identity、decode_latent（unscale + decode）、unit_to_signed（sigmoid 的 [0, 1] → [−1, 1]）。
    `protocol`：主表用的 (取樣器, 步數)；`vis_sampler`：§4.10 規則 3 的視覺化取樣器。
    `backbone`（Phase 17）：擴散網路是 `unet` 還是 `dit`，其他家族為 None。要建哪個網路只問這個欄位與 `space`，
    不比對名字——名字比對在新名字上會安靜地建錯網路（`ddpm_dit_latent` 會被當成潛空間 U-Net）。
    """

    name: str
    family: str
    objective: str | None
    space: str
    samplers: tuple[str, ...]
    protocol: tuple[str, int]
    vis_sampler: str
    checkpoint_stem: str
    checkpoint_seed: int | None
    pixel_transform: str
    knob: str
    display: str
    backbone: str | None = None

    @property
    def is_diffusion(self) -> bool:
        return self.family == "diffusion"

    def is_conditional(self, sampler: str) -> bool:
        """只有 C-link 的 `prior` 是無條件的（§4.7 第 3 項）：N(0, I) 不知道類別。"""
        return not (self.family == "ae_prior" and sampler == "prior")


_BASE_SPECS: dict[str, ModelSpec] = {
    # Phase 18：基準的權重另有三個取樣器（§4.6）——`ddimmid`、`ddimflow`、`midflow`，都只在整數時間步上呼叫網路。
    "ddpm_unet_pixel": ModelSpec(
        "ddpm_unet_pixel", "diffusion", "eps", "pixel", ("ancestral", "ddim", "ddimmid", "ddimflow", "midflow"), ("ancestral", 1000),
        "ddim", "ddpm_unet_pixel", None, "identity", "w", "baseline DDPM", backbone="unet",
    ),
    "fm_unet_pixel": ModelSpec(
        "fm_unet_pixel", "diffusion", "velocity", "pixel", ("euler", "heun", "midpoint"), ("euler", 50),
        "euler", "fm_unet_pixel", None, "identity", "w", "Flow Matching", backbone="unet",
    ),
    "ddpm_unet_latent": ModelSpec(
        "ddpm_unet_latent", "diffusion", "eps", "latent", ("ancestral", "ddim"), ("ancestral", 1000),
        "ddim", "ddpm_unet_latent", None, "decode_latent", "w", "latent DDPM", backbone="unet",
    ),
    "ddpm_dit_pixel": ModelSpec(
        "ddpm_dit_pixel", "diffusion", "eps", "pixel", ("ancestral", "ddim"), ("ancestral", 1000),
        "ddim", "ddpm_dit_pixel", None, "identity", "w", "DiT", backbone="dit",
    ),
    "cvae_bern_pixel": ModelSpec(
        "cvae_bern_pixel", "vae", None, "pixel", ("prior", "gmm", "gauss"), ("prior", 1),
        "prior", "cvae_bern_pixel", None, "unit_to_signed", "tau", "VAE",
    ),
    "cgan_sn_pixel": ModelSpec(
        "cgan_sn_pixel", "gan", None, "pixel", ("direct",), ("direct", 1),
        "direct", "cgan_sn_pixel", None, "identity", "psi", "GAN",
    ),
    "cgan_mlp2014_pixel": ModelSpec(
        "cgan_mlp2014_pixel", "gan", None, "pixel", ("direct",), ("direct", 1),
        "direct", "cgan_mlp2014_pixel", None, "unit_to_signed", "psi", "MLP GAN 2014",
    ),
    "ae_prior_latent": ModelSpec(
        "ae_prior_latent", "ae_prior", None, "latent", ("prior", "gauss", "gmm"), ("gmm", 1),
        "gmm", "ae", 0, "identity", "tau", "AE + prior",
    ),
}


# Phase 17 的三個變因組合（§4.8）：自成一張表，鍵就是 `matrix.COMBINATION_MODELS`。協定取樣器是那一族 50 步的確定性取樣器
# （§4.9 Phase 17 第 2 點：組合不跑 1000 步）；`ddpm_dit_latent` 仍列出祖先取樣，之後要補格位時不必再動這裡。
_COMBINATION_SPECS: dict[str, ModelSpec] = {
    "fm_unet_latent": ModelSpec(
        "fm_unet_latent", "diffusion", "velocity", "latent", ("euler",), ("euler", 50),
        "euler", "fm_unet_latent", None, "decode_latent", "w", "latent Flow Matching", backbone="unet",
    ),
    "ddpm_dit_latent": ModelSpec(
        "ddpm_dit_latent", "diffusion", "eps", "latent", ("ancestral", "ddim"), ("ddim", 50),
        "ddim", "ddpm_dit_latent", None, "decode_latent", "w", "latent DiT", backbone="dit",
    ),
    "fm_dit_latent": ModelSpec(
        "fm_dit_latent", "diffusion", "velocity", "latent", ("euler",), ("euler", 50),
        "euler", "fm_dit_latent", None, "decode_latent", "w", "latent Flow Matching DiT", backbone="dit",
    ),
}
assert tuple(_COMBINATION_SPECS) == COMBINATION_MODELS


def spec(name: str) -> ModelSpec:
    """模型或變體的描述。變體沿用基底的一切，只換名字與 checkpoint 的檔名（有訓練的變體）。"""
    if name in _BASE_SPECS:
        return _BASE_SPECS[name]
    if name in _COMBINATION_SPECS:
        return _COMBINATION_SPECS[name]
    if name in ALL_VARIANTS:
        variant = ALL_VARIANTS[name]
        # 基底可以是 Phase 17 的組合配方（Phase 18 的 `ddpm_dit_latent_b8`、`ddpm_dit_latent_p2`）：兩張表都要查
        base = _BASE_SPECS[variant.base] if variant.base in _BASE_SPECS else _COMBINATION_SPECS[variant.base]
        stem = name if variant.trained else base.checkpoint_stem
        return replace(base, name=name, checkpoint_stem=stem)
    raise ValueError(f"未知模型 {name!r}；登錄的是 {tuple(_BASE_SPECS)} 與變體 {tuple(ALL_VARIANTS)}")


def latent_dit_config(profile: Profile) -> DiTConfig:
    """潛空間 DiT 的設定（§4.4 的 Phase 17 段）：DiT 的設定原樣，只換輸入的形狀（自編碼器的潛碼）與 patch 大小。

    對已經換過的 profile 再呼叫一次結果相同（輸入只看自編碼器的設定），所以 `config_for` 與 `build_network` 都可以放心呼叫。
    """
    return replace(
        profile.dit,
        image_size=profile.ae.image_size // 4,
        in_channels=profile.ae.z_channels,
        patch_size=LATENT_DIT_PATCH_SIZE,
    )


def dit_config_for(name: str, profile: Profile) -> DiTConfig:
    """`name` 這個 DiT 實際用的設定：潛空間的先換成潛碼的形狀與 patch 1，再套變體對 `dit` 區塊的覆寫。

    順序要緊：Phase 18 的 `ddpm_dit_latent_p2` 覆寫的是 patch 大小，而 `latent_dit_config` 會把它設回 1；反過來做，
    建出來的就是 patch 1 的網路，名字卻寫著 p2。對已經過 `config_for` 的 profile 再算一次結果相同。
    """
    s = spec(name)
    config = latent_dit_config(profile) if s.space == "latent" else profile.dit
    variant = ALL_VARIANTS.get(name)
    if variant is not None and variant.profile_field == "dit":
        config = replace(config, **dict(variant.overrides))
    return config


def config_for(name: str, profile: Profile) -> Profile:
    """變體的 profile：把它覆寫的欄位套進對應的設定區塊；基底模型原樣回傳。

    潛空間 DiT（Phase 17 的組合配方與 Phase 18 以它們為基底的變體）把 `dit` 區塊換成它實際用的設定，格位與訓練摘要的
    `metadata.config.dit` 才會自己說明 patch 與形狀。變體的覆寫套在那之後。
    """
    base_model(name)  # 未知名字在這裡就報錯
    s = spec(name)
    latent_dit = (s.backbone, s.space) == ("dit", "latent")
    if latent_dit:
        profile = replace(profile, dit=dit_config_for(name, profile))
    variant = ALL_VARIANTS.get(name)
    if variant is None or (latent_dit and variant.profile_field == "dit"):
        # 沒有覆寫，或覆寫的是潛空間 DiT 的 `dit` 區塊——那已經在 `dit_config_for` 裡照正確的順序套過了
        return profile
    block = getattr(profile, variant.profile_field)
    return replace(profile, **{variant.profile_field: replace(block, **dict(variant.overrides))})


def checkpoint_path(name: str, train_seed: int, smoke: bool) -> Path:
    """`checkpoints/{prefix}{stem}_s{seed}.pt`。smoke 的 checkpoint 與正式的分開（`-09`）。"""
    s = spec(name)
    seed = train_seed if s.checkpoint_seed is None else s.checkpoint_seed
    prefix = "smoke_" if smoke else ""
    return CHECKPOINT_DIR / f"{prefix}{s.checkpoint_stem}_s{seed}.pt"


def autoencoder_path(smoke: bool) -> Path:
    """軸向 C 與 C-link 共用的 `ae_s0.pt`（§4.8）。"""
    return CHECKPOINT_DIR / ("smoke_ae_s0.pt" if smoke else "ae_s0.pt")


def load_autoencoder(profile: Profile, smoke: bool, device: torch.device | str) -> LatentWrapper:
    path = autoencoder_path(smoke)
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}；請先跑 scripts/train_ae.py")
    return load_latent_wrapper(path, profile.ae, device)


def train_summary_path(name: str, train_seed: int) -> Path | None:
    """訓練摘要 JSON：主矩陣的模型在 `results/train/`，有訓練的變體在 `results/phase8/ablation/train/`，
    C-link 沒有自己的訓練（回 None；它的自編碼器欄位另從 `ae_s0.json` 讀）。
    Phase 11 的預算探針是先導矩陣的主格位，摘要與主模型一起在 `results/train/`。"""
    s = spec(name)
    if s.family == "ae_prior":
        return None
    if name in PILOT_VARIANTS or name in PRIMARY_VARIANTS:
        return TRAIN_RESULTS_DIR / f"{name}_s{train_seed}.json"
    if name in VARIANTS:
        if not VARIANTS[name].trained:
            return TRAIN_RESULTS_DIR / f"{s.checkpoint_stem}_s{train_seed}.json"
        return ABLATION_TRAIN_DIR / f"{name}_s{train_seed}.json"
    return TRAIN_RESULTS_DIR / f"{name}_s{train_seed}.json"


# --------------------------------------------------------------------------------------
# 建構與載入
# --------------------------------------------------------------------------------------


def gan_config_for(name: str, profile: Profile):
    """GAN 家族的設定區塊：F0（`cgan_mlp2014_pixel` 與它的變體）走 `profile.gan2014`，其餘走 `profile.gan`。

    這條規則只寫在這裡；`build_network`、`LoadedModel.gan_config` 與 `scripts/train_gan.py` 都問它。
    """
    return profile.gan2014 if base_model(name) == "cgan_mlp2014_pixel" else profile.gan


def build_network(name: str, profile: Profile) -> nn.Module:
    """依 profile 建網路（不載權重）。`profile` 應是 `config_for(name, ...)` 的結果。

    擴散模型照 §4.4：像素 U-Net、潛空間 U-Net（只換進出通道）、DiT。
    設定 E／F 的網路是 Phase 8 任務 2 與 3 加入的；沒有自己網路的模型（C-link 讀自編碼器）在這裡明說，而不是建錯的東西。
    """
    s = spec(name)
    if s.family == "diffusion":
        # 骨幹問 spec（變體沿用基底的 spec，所以 Phase 11 的預算探針 `ddpm_dit_pixel_b2` 仍是 DiT；比對名字本身會把它
        # 建成 U-Net，CHANGELOG 2026-09-17-05）。Phase 17 的潛空間 DiT 在這裡自己推導設定，不依賴呼叫端先過 `config_for`：
        # `sample.py` 就不經過它，而 patch 1 的潛空間 DiT 與像素 DiT 的權重形狀完全相同（位置嵌入不存檔），
        # 建成像素的網路再載入潛空間的權重，`load_state_dict` 不會報錯。
        if s.backbone == "dit":
            return DiT(dit_config_for(name, profile))
        if s.space == "latent":
            z = profile.ae.z_channels
            return UNet(replace(profile.unet, in_channels=z, out_channels=z))
        return UNet(profile.unet)
    if s.family == "vae":
        from genlab.nn import vae as vae_module  # Phase 8 任務 2

        return vae_module.CVAE(profile.vae)
    if s.family == "gan":
        from genlab.nn import gan as gan_module  # Phase 8 任務 3

        return gan_module.build_generator(gan_config_for(name, profile))
    raise ValueError(f"{name!r}（家族 {s.family}）沒有自己的網路；C-link 讀自編碼器")


def training_loss_fn(
    name: str, profile: Profile, *, schedule: NoiseSchedule | None = None, wrapper: LatentWrapper | None = None
) -> LossFn:
    """`training.train()` 用的損失，依模型的家族、訓練目標與操作空間組出（§4.4、§4.5）。`profile` 應是 `config_for` 的結果。

    擴散網路：標籤先以 `p_uncond` 逐樣本換成 null token（CFG 的訓練端，§4.2），再依目標算損失——像素空間的 ε 模型走
    `ddpm_loss`，速度模型走 `flow_loss`（沒有雜訊排程）。軸向 B 換掉的就是這一個分支：路徑與被回歸的量不同，其餘
    （丟棄的機率、generator 的用法、抽樣的順序）完全相同，§1.2 的「單一變因」在程式上長這樣。潛空間模型每一步先把影像
    編碼成後驗樣本再算損失（`latent_loss_fn`，§4.4 的 on the fly）：ε 模型是 `ddpm_loss`，Phase 17 的速度模型是 `flow_loss`。VAE 是負 ELBO。GAN 家族走自己的迴圈
    （`training_gan.train_gan`），沒有單一的損失函式，這裡明白拒絕。

    原本寫在 `scripts/train.py` 的 `main()` 裡；Phase 10 的 `scripts/train_cost.py` 要用同一個損失量訓練成本，
    所以搬到登錄表，兩支腳本問同一個地方（§2.2 第 4 條）。generator 的使用順序與原本相同，同一個種子的軌跡不變。
    """
    s = spec(name)
    if s.family == "vae":
        return negative_elbo_loss_fn(profile.vae)
    if s.family != "diffusion":
        raise ValueError(f"{name!r}（家族 {s.family}）沒有給 training.train() 的單一損失；GAN 走 training_gan.train_gan")
    p_uncond = profile.train.p_uncond
    # null token 的索引只看設定，不需要先建一個模型出來問它：模型必須在 train() 內部播種之後才建構。
    null_index = profile.unet.num_classes
    if s.space == "latent":
        if wrapper is None:
            raise ValueError(f"{name!r} 在潛空間訓練，要傳自編碼器的 wrapper")
        if s.objective == "velocity":
            # Phase 17：潛空間的 Flow Matching。`latent_loss_fn` 以 (model, latents, labels, schedule, generator) 呼叫損失，
            # 而 `flow_loss` 沒有 schedule，這個轉接函式把那個位置丟掉；編碼、丟標籤、抽樣的順序與潛空間的 ε 模型相同。
            # 目標的判斷必須在這個分支裡：寫在外面的話，潛空間的速度模型會安靜地用 ε 損失訓練、再被當成速度場去積分。
            def latent_flow_loss(net, latents, labels, schedule, generator):  # noqa: ANN001, ANN202
                return flow_loss(net, latents, labels, generator)

            return latent_loss_fn(wrapper, None, latent_flow_loss, p_uncond, null_index)
        if schedule is None:
            raise ValueError(f"{name!r} 是潛空間的 ε 模型，要傳 schedule")
        return latent_loss_fn(wrapper, schedule, ddpm_loss, p_uncond, null_index)
    if s.objective == "velocity":

        def velocity_loss(net: nn.Module, images: Tensor, labels: Tensor, generator: torch.Generator) -> Tensor:
            # 標籤丟棄用的是同一個 generator，所以它也由訓練種子決定（§2.3 第 3 條）。
            return flow_loss(net, images, drop_labels(labels, p_uncond, null_index, generator), generator)

        return velocity_loss
    if schedule is None:
        raise ValueError(f"{name!r} 是 ε 模型，要傳 schedule")

    def epsilon_loss(net: nn.Module, images: Tensor, labels: Tensor, generator: torch.Generator) -> Tensor:
        return ddpm_loss(net, images, drop_labels(labels, p_uncond, null_index, generator), schedule, generator)

    return epsilon_loss


@dataclass
class LoadedModel:
    """評估與畫圖用的一組東西：spec、套用變體後的 profile、取樣網路（EMA 權重）、自編碼器包裝。"""

    spec: ModelSpec
    profile: Profile
    network: nn.Module | None
    wrapper: LatentWrapper | None

    @property
    def gan_config(self):
        return gan_config_for(self.spec.name, self.profile)


def load_trained(
    name: str, train_seed: int, profile: Profile, device: torch.device | str, smoke: bool
) -> LoadedModel:
    """載入一個模型的 EMA 權重（§4.5：取樣與評估一律用 EMA）與它需要的自編碼器。

    `profile` 可以是原始的 profile；變體的覆寫在這裡套上，回傳的 `LoadedModel.profile`
    才是寫進 metadata 的那一份。找不到 checkpoint 就 FileNotFoundError，訊息說要先訓練誰。
    """
    s = spec(name)
    profile = config_for(name, profile)
    wrapper = load_autoencoder(profile, smoke, device) if s.space == "latent" else None
    if s.family == "ae_prior":
        return LoadedModel(s, profile, None, wrapper)
    path = checkpoint_path(name, train_seed, smoke)
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}；請先訓練 {name}（種子 {train_seed}）")
    network = load_ema_model(build_network(name, profile), path, device)
    return LoadedModel(s, profile, network, wrapper)


# --------------------------------------------------------------------------------------
# 取樣形狀、像素轉換、取樣器
# --------------------------------------------------------------------------------------


def sample_shape(loaded: LoadedModel) -> tuple[int, ...]:
    """取樣器工作的單張形狀：像素擴散是資料集的 (C, H, W)（MNIST (1, 28, 28)、CIFAR-10 (3, 32, 32)）、
    潛空間是自編碼器的潛碼（MNIST (4, 7, 7)）、VAE (d_z,)、GAN (z_dim,)。"""
    s, p = loaded.spec, loaded.profile
    if s.family == "diffusion":
        return loaded.wrapper.latent_shape if s.space == "latent" else p.data.image_shape
    if s.family == "vae":
        return (p.vae.d_z,)
    if s.family == "gan":
        return (loaded.gan_config.z_dim,)
    return loaded.wrapper.latent_shape  # ae_prior


def pixel_transform(loaded: LoadedModel) -> Callable[[Tensor], Tensor] | None:
    """`generate_set` 的 `to_pixels`：None（恆等）、潛空間的 unscale + decode、或 [0, 1] → [−1, 1]。"""
    kind = loaded.spec.pixel_transform
    if kind == "identity":
        return None
    if kind == "decode_latent":
        return loaded.wrapper.decode
    if kind == "unit_to_signed":
        return unit_to_signed
    raise ValueError(f"未知的像素轉換 {kind!r}")


def diffusion_sampler(cell: Cell, model, schedule: NoiseSchedule):
    """擴散取樣器（Phase 17 起五個，Phase 18 起八個）包成 `generate.SamplerFn` 的形狀（原 `evaluate.build_sampler`）。

    `ancestral_sample` 與 `ddim_sample` 都多了 `model` 與 `schedule` 兩個位置引數，
    DDIM 還多一個必填的 `steps`，所以都不能直接當 `SamplerFn` 用。閉包把它們補上。
    `euler_sample` 只多一個 `model`——Flow Matching 沒有雜訊排程（§4.6）；`heun_sample` 與 `midpoint_sample`（Phase 17）的介面與它相同。

    **`steps` 一定要從 cell 傳進來**：漏掉的話 DDIM 會沿用預設值，
    `ddim{10,20,50,100}` 四格就全部變成同一個設定，而四份結果看起來都很正常。

    Phase 18 的三個取樣器都要排程：`ddimmid` 與 `midflow` 是 `ddim_midpoint_sample` 的兩種格點，`ddimflow` 是 `ddim_sample`
    走 `flow_grid_timesteps` 的子序列（那組格點在這裡算一次，不是每個批次算一次）。
    """
    if cell.sampler == "ancestral":
        if cell.steps != schedule.num_timesteps:
            raise ValueError(
                f"祖先取樣會走完全部 T = {schedule.num_timesteps} 步（§4.6），"
                f"但 cell 指定 {cell.steps} 步"
            )

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ancestral_sample(model, schedule, shape, labels, w=w, generator=generator, device=device)

    elif cell.sampler == "ddim":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_sample(
                model, schedule, shape, labels, steps=cell.steps, w=w, generator=generator, device=device
            )

    elif cell.sampler == "euler":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return euler_sample(model, shape, labels, steps=cell.steps, w=w, generator=generator, device=device)

    elif cell.sampler == "heun":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return heun_sample(model, shape, labels, steps=cell.steps, w=w, generator=generator, device=device)

    elif cell.sampler == "midpoint":

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return midpoint_sample(model, shape, labels, steps=cell.steps, w=w, generator=generator, device=device)

    elif cell.sampler in ("ddimmid", "midflow"):
        grid = "ddim" if cell.sampler == "ddimmid" else "flow"

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_midpoint_sample(
                model, schedule, shape, labels, steps=cell.steps, w=w, generator=generator, device=device, grid=grid
            )

    elif cell.sampler == "ddimflow":
        flow_timesteps = flow_grid_timesteps(schedule, cell.steps)

        def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
            return ddim_sample(
                model, schedule, shape, labels, steps=cell.steps, w=w, generator=generator, device=device,
                timesteps=flow_timesteps,
            )

    else:
        raise NotImplementedError(f"取樣器 {cell.sampler} 不是擴散取樣器")
    return sampler


@dataclass
class SamplerBuild:
    """`build_sampler` 的結果：取樣器本身，加上事後密度的擬合紀錄（沒有就是 None）。"""

    sampler: Callable
    fit: dict | None = None


def _encode_mean(
    loaded: LoadedModel, data_generator: torch.Generator | None = None
) -> Callable[[Tensor, Tensor], Tensor]:
    """後驗均值的編碼函式：VAE 看標籤，自編碼器不看。

    VAE 的編碼器看的是它訓練時的資料表示法（主設定是動態二值化的影像，§4.4），
    所以擬合事後密度前先過 `prepare_inputs`；直接餵灰階影像會讓編碼器看到它沒見過的分布。
    """
    if loaded.spec.family == "vae":
        cfg = loaded.profile.vae

        def encode(images: Tensor, labels: Tensor) -> Tensor:
            encoder_input, _ = prepare_inputs(images, cfg, data_generator)
            return loaded.network.encode(encoder_input, labels)[0]

        return encode
    return lambda images, labels: loaded.wrapper.autoencoder.encode(images)[0]


def _decode(loaded: LoadedModel) -> Callable[[Tensor, Tensor], Tensor]:
    """潛碼到影像：VAE 的解碼器（回傳解碼器均值，落在 [0, 1]；見 `nn/vae.py`），C-link 的自編碼器解碼器（原始潛碼，不除 scale_factor）。"""
    if loaded.spec.family == "vae":
        return lambda z, labels: loaded.network.decode(z, labels)
    return lambda z, labels: loaded.wrapper.autoencoder.decode(z)


def build_sampler(
    cell: Cell,
    loaded: LoadedModel,
    schedule: NoiseSchedule | None,
    *,
    device: torch.device | str,
    fit_split: Split | None = None,
) -> SamplerBuild:
    """依 (模型, 取樣器) 組出 `generate.SamplerFn`（§4.6）。

    `gauss`／`gmm` 在這裡就地擬合事後密度：`fit_split` 是訓練集，種子 `fit_seed(model, train_seed)`，
    擬合紀錄（種子、分量數、每類的最終對數似然）回傳給呼叫端寫進 sidecar 與 metadata。
    """
    s = loaded.spec
    if cell.sampler not in s.samplers:
        raise ValueError(f"模型 {s.name!r} 沒有取樣器 {cell.sampler!r}（§4.8 允許的是 {s.samplers}）")
    if s.family == "diffusion":
        return SamplerBuild(diffusion_sampler(cell, loaded.network, schedule))
    if s.family == "gan":
        return SamplerBuild(direct_sampler(loaded.network, z_distribution=loaded.gan_config.z_distribution))
    decode = _decode(loaded)
    if cell.sampler == "prior":
        return SamplerBuild(prior_sampler(decode))

    if fit_split is None:
        raise ValueError(f"{cell.sampler} 取樣器要在訓練集的後驗均值上擬合，請傳 fit_split")
    seed = fit_seed(cell.model, cell.train_seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    # 編碼器輸入的資料表示法（二值化等）用自己的種子，與 GMM 的初始化分開
    data_seed_key = f"fit|data|{cell.model}|s{cell.train_seed}"
    data_generator = torch.Generator(device=device).manual_seed(derive_seed(data_seed_key))
    means = posterior_means(_encode_mean(loaded, data_generator), fit_split.to(device))
    if cell.sampler == "gauss":
        density = fit_class_gaussian(means, fit_split.labels.to(device), ridge=loaded.profile.gmm.ridge)
        fit = {"kind": "gauss", "seed": seed, "seed_key": f"fit|{cell.model}|s{cell.train_seed}",
               "data_seed": derive_seed(data_seed_key), "data_seed_key": data_seed_key,
               "points": int(means.shape[0]), "ridge": loaded.profile.gmm.ridge}
    else:
        gmm_cfg = loaded.profile.gmm
        density = fit_class_gmm(
            means, fit_split.labels.to(device),
            components=gmm_cfg.components, steps=gmm_cfg.em_steps,
            variance_floor=gmm_cfg.variance_floor, generator=generator,
        )
        fit = {
            "kind": "gmm", "seed": seed, "seed_key": f"fit|{cell.model}|s{cell.train_seed}",
            "data_seed": derive_seed(data_seed_key), "data_seed_key": data_seed_key,
            "points": int(means.shape[0]), "components": gmm_cfg.components, "em_steps": gmm_cfg.em_steps,
            "variance_floor": gmm_cfg.variance_floor,
            "final_log_likelihood_per_class": [h[-1] for h in density.log_likelihoods],
        }
    return SamplerBuild(density_sampler(decode, density), fit)


# --------------------------------------------------------------------------------------
# 效率欄（§4.7 第 5 項）
# --------------------------------------------------------------------------------------


def sampling_network(loaded: LoadedModel) -> nn.Module:
    """生成時真正跑的那個網路：擴散網路、VAE 的解碼器、GAN 的生成器、C-link 的自編碼器解碼器。"""
    s = loaded.spec
    if s.family == "diffusion" or s.family == "gan":
        return loaded.network
    if s.family == "vae":
        return loaded.network.decoder
    return loaded.wrapper.autoencoder.decoder


def sampling_params(loaded: LoadedModel) -> int:
    return parameter_count(sampling_network(loaded))


def probe_gflops(loaded: LoadedModel, device: torch.device | str) -> float:
    """單次網路呼叫在 batch 1 的 GFLOPs。

    擴散網路照 `forward_gflops`（在它實際跑的形狀上量：像素是資料集的形狀、潛空間是潛碼的形狀）；
    一次前向的模型直接量它的解碼器／生成器：`FlopCounterMode` 本來就支援 ConvTranspose2d，
    不需要另寫解析公式。
    """
    s = loaded.spec
    net = sampling_network(loaded)
    if s.family == "diffusion":
        return forward_gflops(net, sample_shape(loaded))
    z = torch.zeros(1, *sample_shape(loaded), device=device)
    y = torch.zeros(1, dtype=torch.int64, device=device)
    if s.family == "vae":
        return count_gflops(lambda: net(z, y))
    if s.family == "gan":
        return count_gflops(lambda: net(z, y))
    return count_gflops(lambda: net(z))  # ae_prior：自編碼器的解碼器只吃潛碼


# --------------------------------------------------------------------------------------
# 給 figures.py 與 aggregate.py 的查詢
# --------------------------------------------------------------------------------------


def protocol_cells() -> dict[str, tuple[str, int]]:
    """每個模型的協定 (取樣器, 步數)：V1／V3／V11 每個模型一張，用它挑格位。

    CIFAR-10（plan.md §4.9 Phase 12 第 1 點）：w 網格走 50 步的確定性取樣器，所以基準、潛空間與 DiT 的
    協定格位是 DDIM-50 而不是祖先取樣 1000 步；祖先取樣只在 w = 1 與 w_main 兩點，是軸向 A 的比較對象。
    """
    cells = {name: spec(name).protocol for name in MODELS}
    if dataset_name() == "cifar10":
        for name in ("ddpm_unet_pixel", "ddpm_unet_latent", "ddpm_dit_pixel"):
            cells[name] = ("ddim", 50)
    return cells


def flow_models() -> tuple[str, ...]:
    """用速度而不是 ε 當目標的模型（§4.10 規則 3 的視覺化取樣器要分這個）。"""
    return tuple(name for name in MODELS if spec(name).objective == "velocity")


def trained_recipes() -> tuple[str, ...]:
    """§4.8 的配方：有自己訓練的模型名——主矩陣裡有網路的模型（C-link 沒有），加上 `trained = True` 的變體，順序照 `matrix.py`。

    Phase 10 的 `scripts/train_cost.py` 量它們的訓練成本，`scripts/aggregate.py` 依它排訓練成本表的列；清單只在這裡算。
    """
    trained = tuple(name for name in MODELS if spec(name).family != "ae_prior")
    return trained + tuple(name for name, variant in VARIANTS.items() if variant.trained)


__all__ = [
    "DIFFUSION_SAMPLERS",
    "LoadedModel",
    "ModelSpec",
    "ONE_SHOT_SAMPLERS",
    "SamplerBuild",
    "autoencoder_path",
    "build_network",
    "build_sampler",
    "checkpoint_path",
    "config_for",
    "diffusion_sampler",
    "dit_config_for",
    "flow_models",
    "known_models",
    "latent_dit_config",
    "load_autoencoder",
    "load_trained",
    "pixel_transform",
    "probe_gflops",
    "protocol_cells",
    "sample_shape",
    "sampling_network",
    "sampling_params",
    "spec",
    "train_summary_path",
    "trained_recipes",
    "training_loss_fn",
]
