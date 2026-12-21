# CIFAR-10 的形狀（plan.md §4.1、§4.4 的 Phase 11 段落、Phase 11 任務 3）：每個網路在 3×32×32 上前向，MNIST 的規模一個參數都不變。
"""形狀由設定讀出，這裡釘住兩件事。

一是 CIFAR-10 真的接得起來：每一個看影像的網路在 (B, 3, 32, 32) 上前向，輸出形狀正確；載入器把 torchvision 的
(N, 32, 32, 3) 陣列轉成 (N, 3, 32, 32) 的張量；模糊每個通道各自做。二是 MNIST 沒有被動到：U-Net 與 DiT 的參數量與
單次前向的 GFLOPs 與 v1.3 的參考 JSON 逐一相同——那兩個數字寫在主表與效率表裡，形狀一旦讀錯就會悄悄變掉。
"""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest
import torch

from conftest import ROOT, load_script
from genlab import registry
from genlab.config import DATASET_ENV, DATASET_MARKER, DataConfig, cifar10_smoke_profile, default_profile
from genlab.data import Split, _load_cifar10
from genlab.diffusion.latent import LatentWrapper
from genlab.eval.efficiency import forward_gflops
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.classifier import Classifier
from genlab.nn.dit import DiT
from genlab.nn.gan import MaxoutDiscriminator2014, MLPGenerator2014, ProjectionDiscriminator, build_generator
from genlab.nn.unet import UNet
from genlab.nn.vae import CVAE


@pytest.fixture()
def cifar10_dir(tmp_path, monkeypatch):
    """一個標記為 CIFAR-10 的工作目錄（plan.md §3.2）。"""
    (tmp_path / DATASET_MARKER).write_text(json.dumps({"dataset": "cifar10"}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


def _images(n: int, shape: tuple[int, int, int]) -> torch.Tensor:
    return torch.rand(n, *shape, generator=torch.Generator().manual_seed(0)) * 2.0 - 1.0


def test_split_shape_follows_the_working_directory(cifar10_dir, monkeypatch) -> None:
    labels = torch.zeros(2, dtype=torch.int64)
    Split(images=_images(2, (3, 32, 32)), labels=labels)
    with pytest.raises(ValueError, match="3, 32, 32"):
        Split(images=_images(2, (1, 28, 28)), labels=labels)
    (cifar10_dir / DATASET_MARKER).unlink()
    Split(images=_images(2, (1, 28, 28)), labels=labels)
    with pytest.raises(ValueError, match="1, 28, 28"):
        Split(images=_images(2, (3, 32, 32)), labels=labels)


def test_every_network_runs_on_cifar10_shapes(cifar10_dir) -> None:
    profile = cifar10_smoke_profile()
    x = _images(4, (3, 32, 32))
    y = torch.arange(4, dtype=torch.int64)
    t = torch.full((4,), 10, dtype=torch.int64)

    assert UNet(profile.unet)(x, t, y).shape == (4, 3, 32, 32)
    assert DiT(profile.dit)(x, t, y).shape == (4, 3, 32, 32)

    autoencoder = Autoencoder(profile.ae).eval()
    mu, logvar = autoencoder.encode(x)
    assert mu.shape == logvar.shape == (4, profile.ae.z_channels, 8, 8)
    assert autoencoder.decode(mu).shape == (4, 3, 32, 32)
    assert LatentWrapper(autoencoder, 1.0).latent_shape == (profile.ae.z_channels, 8, 8)
    assert registry.build_network("ddpm_unet_latent", profile)(mu, t, y).shape == mu.shape

    classifier = Classifier(profile.classifier)
    assert classifier(x).shape == (4, 10)
    assert classifier.embed(x).shape == (4, profile.classifier.feature_dim)

    vae = CVAE(profile.vae)
    logits, mu_z, _ = vae(x, y)
    assert logits.shape == (4, 3, 32, 32) and mu_z.shape == (4, profile.vae.d_z)
    assert vae.decode(mu_z, y).shape == (4, 3, 32, 32)

    generator = build_generator(profile.gan)
    z = torch.randn(4, profile.gan.z_dim)
    assert generator(z, y).shape == (4, 3, 32, 32)
    assert ProjectionDiscriminator(profile.gan)(x, y).shape == (4,)

    g2014 = MLPGenerator2014(profile.gan2014)
    assert g2014(torch.rand(4, profile.gan2014.z_dim) * 2 - 1, y).shape == (4, 3, 32, 32)
    assert MaxoutDiscriminator2014(profile.gan2014)((x + 1) / 2, y).shape == (4,)


def test_registry_sample_shape_is_the_dataset_shape(cifar10_dir) -> None:
    profile = cifar10_smoke_profile()
    spec = registry.spec("ddpm_unet_pixel")
    loaded = registry.LoadedModel(spec, profile, UNet(profile.unet), None)
    assert registry.sample_shape(loaded) == (3, 32, 32)


def test_cifar10_loader_turns_channels_last_into_channels_first(tmp_path, monkeypatch) -> None:
    """torchvision 的 CIFAR10 換成替身：只測轉換、數值範圍與大小的斷言，不下載任何東西。"""
    raw = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    raw[:, :, :, 0] = 255  # 紅色通道全亮，其餘全暗
    raw[:, 0, 0, 2] = 128

    class FakeCIFAR10:
        url = "https://example.invalid/cifar-10-python.tar.gz"
        filename = "cifar-10-python.tar.gz"

        def __init__(self, root, train, download):  # noqa: ANN001
            self.data = raw
            self.targets = [0, 1, 2, 3, 4, 5]

    fake_module = types.ModuleType("torchvision.datasets")
    fake_module.CIFAR10 = FakeCIFAR10
    monkeypatch.setitem(sys.modules, "torchvision.datasets", fake_module)
    monkeypatch.chdir(tmp_path)
    (tmp_path / DATASET_MARKER).write_text(json.dumps({"dataset": "cifar10"}), encoding="utf-8")

    data = DataConfig(name="cifar10", channels=3, image_size=32, train_size=6, test_size=6)
    split = _load_cifar10("train", root=tmp_path / "data", download=False, device=None, data=data)
    assert split.images.shape == (6, 3, 32, 32)
    assert split.labels.dtype == torch.int64 and split.labels.tolist() == [0, 1, 2, 3, 4, 5]
    assert torch.all(split.images[:, 0] == 1.0) and torch.all(split.images[:, 1] == -1.0)
    assert abs(float(split.images[0, 2, 0, 0]) - (128 / 255 * 2 - 1)) < 1e-6

    wrong = DataConfig(name="cifar10", channels=3, image_size=32, train_size=7, test_size=6)
    with pytest.raises(RuntimeError, match="7"):
        _load_cifar10("train", root=tmp_path / "data", download=False, device=None, data=wrong)


def test_blur_keeps_colour_channels_apart() -> None:
    reference = load_script("reference")
    images = torch.full((1, 3, 16, 16), -1.0)
    images[0, 1, 8, 8] = 1.0  # 只有綠色通道有一個亮點
    blurred = reference.gaussian_blur(images, 1.0)
    assert blurred.shape == images.shape
    assert torch.allclose(blurred[0, 0], torch.full((16, 16), -1.0))
    assert torch.allclose(blurred[0, 2], torch.full((16, 16), -1.0))
    assert float(blurred[0, 1, 8, 8]) < 1.0 and float(blurred[0, 1, 8, 9]) > -1.0


def test_mnist_network_sizes_match_the_v13_references() -> None:
    """MNIST 的 U-Net 與 DiT 規模與 `results/reference/` 的紀錄逐一相同（形狀改讀設定沒有動到它們）。"""
    profile = default_profile()
    unet_ref = json.loads((ROOT / "results" / "reference" / "unet_params.json").read_text(encoding="utf-8"))
    dit_ref = json.loads((ROOT / "results" / "reference" / "dit_matching.json").read_text(encoding="utf-8"))

    unet = UNet(profile.unet)
    assert sum(p.numel() for p in unet.parameters()) == unet_ref["params"]
    assert forward_gflops(unet, tuple(unet_ref["input_shape"][1:])) == pytest.approx(unet_ref["gflops_forward"], rel=1e-9)

    dit = DiT(profile.dit)
    assert sum(p.numel() for p in dit.parameters()) == dit_ref["params"]
    assert forward_gflops(dit, tuple(dit_ref["input_shape"][1:])) == pytest.approx(dit_ref["gflops_forward"], rel=1e-9)
    assert profile.data.image_shape == tuple(unet_ref["input_shape"][1:]) == tuple(dit_ref["input_shape"][1:])
