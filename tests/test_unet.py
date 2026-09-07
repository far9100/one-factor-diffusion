# U-Net 與其元件的測試。
"""兩件事必須成立，其餘都建立在它們之上：

1. 輸出形狀等於輸入形狀，且同一個類別在 (B, 1, 28, 28) 與 (B, 4, 7, 7) 上都成立。
   後者是軸向 C 的前提——潛空間 7×7 走的是 7 → 4 → 2 這條路徑，固定放大兩倍
   回不去，只有「對齊到 skip 尺寸」的上採樣才行。

2. 向量化的注意力等於逐頭迴圈的樸素實作。reshape / permute / transpose 疊在一起時
   最容易把「頭」與「空間位置」兩個軸弄反，而那種錯誤不會改變形狀，只會安靜地錯。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import UNetConfig
from genlab.nn.blocks import AttentionBlock, ResidualBlock, Upsample, naive_attention_reference
from genlab.nn.embeddings import ClassEmbedding, ConditioningEmbedding, sinusoidal_embedding
from genlab.nn.unet import UNet


def _tiny_config(**overrides) -> UNetConfig:
    base = dict(base_channels=16, channel_mults=(1, 2, 4), num_res_blocks=2, num_groups=8, time_embed_dim=32)
    base.update(overrides)
    return UNetConfig(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# 嵌入
# --------------------------------------------------------------------------------------


def test_sinusoidal_embedding_shape_and_range() -> None:
    emb = sinusoidal_embedding(torch.arange(5), dim=32)
    assert emb.shape == (5, 32)
    assert torch.all(emb.abs() <= 1.0 + 1e-6)


def test_sinusoidal_embedding_accepts_float_timesteps() -> None:
    # Flow Matching 用 t ∈ [0, 1) 乘 1000 送進來（§4.6），所以必須吃浮點。
    emb = sinusoidal_embedding(torch.tensor([0.0, 0.5, 999.7]), dim=16)
    assert emb.shape == (3, 16)
    assert torch.isfinite(emb).all()


def test_sinusoidal_embedding_separates_nearby_timesteps() -> None:
    emb = sinusoidal_embedding(torch.tensor([0.0, 1.0, 500.0]), dim=64)
    assert not torch.allclose(emb[0], emb[1])
    assert (emb[0] - emb[2]).norm() > (emb[0] - emb[1]).norm()


def test_sinusoidal_embedding_rejects_odd_dim() -> None:
    with pytest.raises(ValueError):
        sinusoidal_embedding(torch.arange(3), dim=15)


def test_class_embedding_has_a_null_token() -> None:
    emb = ClassEmbedding(num_classes=10, dim=8)
    assert emb.embedding.num_embeddings == 11
    assert emb.null_index == 10
    assert emb.null_labels(4, "cpu").tolist() == [10] * 4


def test_label_dropping_is_per_sample_and_hits_the_target_rate() -> None:
    emb = ClassEmbedding(num_classes=10, dim=8)
    labels = torch.randint(0, 10, (20_000,))
    generator = torch.Generator().manual_seed(0)
    dropped = emb.drop_to_null(labels, p_uncond=0.1, generator=generator)
    rate = float((dropped == 10).float().mean())
    assert rate == pytest.approx(0.1, abs=0.01)
    # 未被換掉的樣本必須原封不動
    kept = dropped != 10
    assert torch.equal(dropped[kept], labels[kept])


def test_label_dropping_is_a_noop_at_zero_probability() -> None:
    emb = ClassEmbedding(num_classes=10, dim=8)
    labels = torch.randint(0, 10, (32,))
    assert torch.equal(emb.drop_to_null(labels, p_uncond=0.0), labels)


def test_conditioning_is_the_sum_of_time_and_class() -> None:
    cond = ConditioningEmbedding(dim=16, num_classes=10)
    t = torch.tensor([3, 7])
    y = torch.tensor([1, 10])
    expected = cond.time(t) + cond.label(y)
    assert torch.allclose(cond(t, y), expected)


# --------------------------------------------------------------------------------------
# 注意力
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("channels", "heads", "size"), [(32, 4, 7), (16, 2, 4), (64, 4, 14)])
def test_attention_matches_naive_per_head_loop(channels: int, heads: int, size: int) -> None:
    torch.manual_seed(0)
    block = AttentionBlock(channels, num_heads=heads).eval()
    # proj 預設零初始化，那會讓兩邊都等於 x 而使測試失去意義；這裡填入隨機權重。
    torch.nn.init.normal_(block.proj.weight, std=0.1)
    torch.nn.init.normal_(block.proj.bias, std=0.1)

    x = torch.randn(3, channels, size, size)
    with torch.no_grad():
        assert torch.allclose(block(x), naive_attention_reference(block, x), atol=1e-5)


def test_attention_output_is_identity_at_initialisation() -> None:
    block = AttentionBlock(32, num_heads=4).eval()
    x = torch.randn(2, 32, 7, 7)
    with torch.no_grad():
        assert torch.allclose(block(x), x)


def test_attention_rejects_indivisible_head_count() -> None:
    with pytest.raises(ValueError):
        AttentionBlock(30, num_heads=4)


# --------------------------------------------------------------------------------------
# 元件
# --------------------------------------------------------------------------------------


def test_residual_block_changes_channels_and_uses_the_condition() -> None:
    block = ResidualBlock(8, 16, cond_dim=12).eval()
    x = torch.randn(2, 8, 7, 7)
    cond_a = torch.randn(2, 12)
    cond_b = torch.randn(2, 12)
    with torch.no_grad():
        out_a = block(x, cond_a)
        out_b = block(x, cond_b)
    assert out_a.shape == (2, 16, 7, 7)
    assert not torch.allclose(out_a, out_b), "條件向量沒有影響輸出"


def test_upsample_hits_an_odd_target_size() -> None:
    # 7×7 潛空間的關鍵：2 → 4 → 7，固定放大兩倍做不到。
    up = Upsample(8).eval()
    with torch.no_grad():
        assert up(torch.randn(2, 8, 2, 2), (4, 4)).shape == (2, 8, 4, 4)
        assert up(torch.randn(2, 8, 4, 4), (7, 7)).shape == (2, 8, 7, 7)


# --------------------------------------------------------------------------------------
# U-Net
# --------------------------------------------------------------------------------------


def test_unet_preserves_pixel_shape() -> None:
    net = UNet(_tiny_config(in_channels=1, out_channels=1)).eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        out = net(x, torch.tensor([0, 999]), torch.tensor([3, 10]))
    assert out.shape == x.shape


def test_unet_preserves_latent_shape() -> None:
    """軸向 C：同一個類別要在 7×7、4 通道上運作（7 → 4 → 2 → 4 → 7）。"""
    net = UNet(_tiny_config(in_channels=4, out_channels=4)).eval()
    x = torch.randn(2, 4, 7, 7)
    with torch.no_grad():
        out = net(x, torch.tensor([10, 20]), torch.tensor([0, 9]))
    assert out.shape == x.shape


def test_unet_output_is_zero_at_initialisation() -> None:
    # 輸出層零初始化，所以第一步的損失恰好是 ‖ε‖²，梯度不會被隨機的大幅輸出帶偏。
    net = UNet(_tiny_config()).eval()
    with torch.no_grad():
        out = net(torch.randn(2, 1, 28, 28), torch.tensor([5, 5]), torch.tensor([1, 2]))
    assert torch.count_nonzero(out) == 0


def test_unet_consumes_every_skip() -> None:
    # forward 內的 assert 會在上下行不對稱時觸發；這裡確保它真的被執行到。
    net = UNet(_tiny_config()).eval()
    with torch.no_grad():
        net(torch.randn(1, 1, 28, 28), torch.tensor([0]), torch.tensor([0]))


def test_unet_responds_to_timestep_and_label() -> None:
    torch.manual_seed(0)
    net = UNet(_tiny_config()).eval()
    # 輸出層是零初始化的，所以要先給它非零權重才看得出差異。
    torch.nn.init.normal_(net.out_conv.weight, std=0.05)
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        a = net(x, torch.tensor([10]), torch.tensor([3]))
        b = net(x, torch.tensor([900]), torch.tensor([3]))
        c = net(x, torch.tensor([10]), torch.tensor([7]))
        d = net(x, torch.tensor([10]), torch.tensor([10]))  # null token
    assert not torch.allclose(a, b), "時間步沒有影響輸出"
    assert not torch.allclose(a, c), "類別沒有影響輸出"
    assert not torch.allclose(a, d), "null token 與真實類別的輸出相同"


def test_unet_parameter_count_is_in_the_expected_range() -> None:
    """完整設定的參數量：§4.4 估計「約 12 M」，Phase 5 會拿實測值當 DiT 的配對目標。"""
    net = UNet(UNetConfig())
    params = net.num_parameters()
    assert 8_000_000 < params < 16_000_000, f"參數量 {params} 落在預期範圍外"
