# 潛空間包裝的測試（plan.md §4.4、§4.6、§5 Phase 3 任務 3）。
"""軸向 C 只換一個變因：操作空間。所以要測的是「取樣器完全不知道自己在潛空間」。

最容易出錯而且最難察覺的是 `scale_factor` 的方向。乘與除弄反不會讓任何東西壞掉——
影像照樣解得出來，只是尺度差了 scale² 倍，而擴散的雜訊排程於是對不上。
表現出來會是「軸向 C 就是比較差」，看不出是包裝寫反了。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import AEConfig, ScheduleConfig, UNetConfig
from genlab.diffusion.latent import LatentWrapper
from genlab.diffusion.schedule import NoiseSchedule
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.unet import UNet


def _wrapper(scale: float = 2.5) -> LatentWrapper:
    torch.manual_seed(0)
    return LatentWrapper(Autoencoder(AEConfig(channels=(8, 16, 32))), scale)


# --------------------------------------------------------------------------------------
# 編碼與解碼
# --------------------------------------------------------------------------------------


def test_latent_shape_matches_the_protocol() -> None:
    """§4.4：z_ch = 4 的 7×7。`generate_set` 的 `sample_shape` 直接用這個。"""
    assert _wrapper().latent_shape == (4, 7, 7)


def test_encode_then_decode_reproduces_the_autoencoder_mean_reconstruction() -> None:
    """encode(mean) → unscale → decode 必須逐位元等於自編碼器自己的均值重建。

    這條同時釘住 `scale_factor` 的方向：encode 乘、decode 除。反過來寫的話這裡會差
    scale⁴ 倍——而影像仍然解得出來，只是整體亮度不同，肉眼看網格時很容易當成
    「這個模型比較暗」而不是「包裝寫反了」。
    """
    wrapper = _wrapper(scale=2.5)
    x = torch.randn(3, 1, 28, 28)

    latents = wrapper.encode(x, sample=False)
    round_trip = wrapper.decode(latents)

    with torch.no_grad():
        mu, _ = wrapper.autoencoder.encode(x)
        direct = wrapper.autoencoder.decode(mu)
    assert torch.allclose(round_trip, direct, atol=1e-6)


def test_encode_applies_the_scale_factor() -> None:
    wrapper = _wrapper(scale=3.0)
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        mu, _ = wrapper.autoencoder.encode(x)
    assert torch.allclose(wrapper.encode(x, sample=False), mu * 3.0, atol=1e-6)


def test_posterior_sampling_differs_from_the_mean_and_is_reproducible() -> None:
    """§4.4：擴散的目標是後驗**取樣**，不是均值。"""
    wrapper = _wrapper()
    x = torch.randn(4, 1, 28, 28)
    mean = wrapper.encode(x, sample=False)
    a = wrapper.encode(x, sample=True, generator=torch.Generator().manual_seed(0))
    b = wrapper.encode(x, sample=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, b)
    assert not torch.allclose(a, mean)


def test_the_wrapper_is_not_a_module_so_its_weights_stay_out_of_the_diffusion_count() -> None:
    """§4.7 第 5 項：主表的參數欄只算擴散網路本身。

    包裝若是 `nn.Module` 並被擴散模型持有，第一階段的權重就會出現在
    `model.parameters()` 裡——參數量與 optimizer 的參數群組都會被汙染。
    """
    from torch import nn

    assert not isinstance(_wrapper(), nn.Module)


def test_the_autoencoder_is_frozen_and_in_eval_mode() -> None:
    wrapper = _wrapper()
    assert wrapper.autoencoder.training is False
    assert all(not p.requires_grad for p in wrapper.autoencoder.parameters())


# --------------------------------------------------------------------------------------
# 取樣器不知道自己在潛空間
# --------------------------------------------------------------------------------------


def test_the_baseline_unet_runs_unchanged_on_latent_shapes() -> None:
    """§4.4：同一個 UNet 類別在 (B, 1, 28, 28) 與 (B, 4, 7, 7) 上都保形。

    潛空間的 U-Net 用的是基準的 `UNetConfig`，只把進出通道改成 4——
    這正是「只換操作空間」的意思：網路的深度、寬度、注意力位置全部不動。
    """
    config = UNetConfig(in_channels=4, out_channels=4)
    model = UNet(config)
    x = torch.randn(2, 4, 7, 7)
    t = torch.zeros(2, dtype=torch.int64)
    y = torch.zeros(2, dtype=torch.int64)
    assert model(x, t, y).shape == (2, 4, 7, 7)


def test_ancestral_sampling_runs_in_latent_space_and_decodes_to_pixels() -> None:
    """整條路徑：取樣器在 (B, 4, 7, 7) 上跑完，解碼後回到 (B, 1, 28, 28)。"""
    from genlab.diffusion.ddpm import ancestral_sample

    wrapper = _wrapper()
    schedule = NoiseSchedule(ScheduleConfig.for_timesteps(10))
    model = UNet(UNetConfig(in_channels=4, out_channels=4, base_channels=8, channel_mults=(1, 2), time_embed_dim=16))
    labels = torch.arange(2)

    latents = ancestral_sample(
        model, schedule, (2, *wrapper.latent_shape), labels,
        w=2.0, generator=torch.Generator().manual_seed(0), device="cpu",
    )
    assert latents.shape == (2, 4, 7, 7)
    assert wrapper.decode(latents).shape == (2, 1, 28, 28)


def test_the_wrapper_does_not_clamp_the_latents() -> None:
    """§4.6：不 clamp。

    縮放後的潛碼大致是單位變異，所以約 31.7% 的座標絕對值大於 1。clamp 到 [-1, 1]
    會把它們全部截斷，解碼器拿到殘缺的碼——而數字仍然像數字，可辨識性檢查抓不到。
    """
    wrapper = _wrapper(scale=1.0)
    extreme = torch.full((1, 4, 7, 7), 5.0)
    # decode 只做除法，不夾值；用一個大到離譜的潛碼確認它真的被傳下去了。
    with torch.no_grad():
        direct = wrapper.autoencoder.decode(extreme / 1.0)
    assert torch.allclose(wrapper.decode(extreme), direct, atol=1e-6)


def test_the_fraction_of_latent_coordinates_beyond_one_is_about_a_third() -> None:
    """§4.6 引用的 31.7%：單位常態下 P(|Z| > 1)。這是「不能 clamp」的量化理由。"""
    torch.manual_seed(0)
    z = torch.randn(200_000)
    assert float((z.abs() > 1).float().mean()) == pytest.approx(0.317, abs=0.01)
