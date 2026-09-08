# DiT 骨幹的測試（plan.md §4.4、§5 Phase 5 任務 1）。
"""三件事錯了不會報錯，只會讓軸向 D「看起來就是比較差」。

一、**patch 的攤平順序**。`patchify` 與位置嵌入必須用同一個順序（列優先）。
不一致的話每個 patch 拿到的是別人的位置，網路仍然訓練得起來——它會去適應那個錯誤的
映射——只是影像的空間關係整個被打亂，而形狀、損失曲線、樣本都看不出異常。

二、**零初始化**。adaLN-Zero 的整個設計依賴「初始化時每個 block 是恆等映射、
網路輸出恰好是 0」。漏掉其中一處（只做 gate、忘了最後一層）不會有任何徵兆，
只是訓練初期不穩，而那會被讀成「Transformer 比較難訓練」。

三、**多頭注意力的維度對調**。向量化版本把 reshape、permute 與 batched matmul 疊在
一起，任何一步寫錯形狀仍然對得上，只是每個頭看到別人的 key。逐頭迴圈的樸素實作
是唯一的參照。

這三條合起來就是 §5 Phase 5 任務 1 指定的測試。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import DiTConfig, replace
from genlab.nn.dit import (
    Attention,
    DiT,
    DiTBlock,
    modulate,
    naive_attention_reference,
    patchify,
    unpatchify,
)
from genlab.nn.embeddings import sincos_2d_embedding


def _small() -> DiTConfig:
    # 小到測試快，但每一個結構性質都保留：p=2、多頭、多層。
    return DiTConfig(hidden_size=32, depth=2, num_heads=4, time_embed_dim=16)


# --------------------------------------------------------------------------------------
# patchify / unpatchify
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("size", "patch", "channels"), [(28, 2, 1), (28, 4, 1), (8, 2, 3)])
def test_unpatchify_inverts_patchify(size: int, patch: int, channels: int) -> None:
    x = torch.randn(3, channels, size, size)
    grid = size // patch
    assert torch.equal(unpatchify(patchify(x, patch), patch, grid, grid, channels), x)


def test_patchify_is_row_major_and_keeps_each_patch_contiguous() -> None:
    """token 0 是左上角、往右走完一列再換下一列，且一個 token 就是一個 patch。

    只測往返的話，行優先與列優先**都會通過**——兩個逆運算互相抵銷。
    這裡直接指定內容：把每個 patch 填上它的序號，再檢查 token 的順序。
    """
    p, grid = 2, 3
    x = torch.zeros(1, 1, p * grid, p * grid)
    for row in range(grid):
        for col in range(grid):
            x[0, 0, row * p : (row + 1) * p, col * p : (col + 1) * p] = row * grid + col

    tokens = patchify(x, p)[0]
    assert tokens.shape == (grid * grid, p * p)
    for index in range(grid * grid):
        assert torch.equal(tokens[index], torch.full((p * p,), float(index))), (
            f"token {index} 不是第 {index} 個 patch；攤平順序不是列優先"
        )


def test_position_embedding_has_one_row_per_patch_in_the_same_order() -> None:
    # 位置嵌入的列數與順序必須與 patchify 對得上。逐列相異保證它真的在區分位置。
    grid, dim = 14, 32
    pos = sincos_2d_embedding(grid, grid, dim)
    assert pos.shape == (grid * grid, dim)
    assert len({tuple(row.tolist()) for row in pos}) == grid * grid
    # 前半編碼列、後半編碼行：同一列的 token 共用前半。
    assert torch.equal(pos[0, : dim // 2], pos[1, : dim // 2])
    assert not torch.equal(pos[0, dim // 2 :], pos[1, dim // 2 :])
    # 換一列則前半不同。
    assert not torch.equal(pos[0, : dim // 2], pos[grid, : dim // 2])


def test_position_embedding_rejects_a_dimension_that_is_not_a_multiple_of_four() -> None:
    with pytest.raises(ValueError, match="4 的倍數"):
        sincos_2d_embedding(4, 4, 30)


# --------------------------------------------------------------------------------------
# 零初始化
# --------------------------------------------------------------------------------------


def test_each_block_is_the_identity_at_initialisation() -> None:
    torch.manual_seed(0)
    block = DiTBlock(32, 4, 4.0)
    x = torch.randn(2, 9, 32)
    c = torch.randn(2, 32)
    assert torch.equal(block(x, c), x), "初始化時 block 必須是恆等映射（adaLN-Zero）"


def test_network_output_is_exactly_zero_at_initialisation() -> None:
    torch.manual_seed(0)
    model = DiT(_small())
    out = model(torch.randn(2, 1, 28, 28), torch.randint(0, 1000, (2,)), torch.tensor([1, 9]))
    assert float(out.detach().abs().max()) == 0.0, "初始化時輸出必須恰好是 0"


def test_zeroing_only_the_gates_would_not_be_enough() -> None:
    """守門：最後一層也必須零初始化。

    把最後一層的權重換成隨機值之後，輸出仍然是 0（因為 block 是恆等、調變也是 0），
    但那是**巧合**——一旦任何一個 gate 打開，最後一層的隨機性就直接進入輸出。
    這裡把 gate 打開來檢查兩處是否都歸零了。
    """
    torch.manual_seed(0)
    model = DiT(_small())
    # 打開所有 gate（把調變的 bias 設成非零），輸出仍應為 0，因為最後一層是零的。
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[1].bias, std=1.0)
    out = model(torch.randn(2, 1, 28, 28), torch.randint(0, 1000, (2,)), torch.tensor([1, 9]))
    assert float(out.detach().abs().max()) == 0.0, "最後一層沒有零初始化"


def test_modulate_is_the_identity_at_zero() -> None:
    x = torch.randn(2, 5, 8)
    zeros = torch.zeros(2, 8)
    assert torch.equal(modulate(x, zeros, zeros), x), "scale 寫成 scale 而不是 1 + scale"


# --------------------------------------------------------------------------------------
# 形狀與介面
# --------------------------------------------------------------------------------------


def test_forward_returns_the_input_shape() -> None:
    model = DiT(_small())
    for batch in (1, 3):
        out = model(
            torch.randn(batch, 1, 28, 28),
            torch.randint(0, 1000, (batch,)),
            torch.randint(0, 10, (batch,)),
        )
        assert out.shape == (batch, 1, 28, 28)


def test_null_label_index_is_the_extra_embedding_row() -> None:
    # 取樣器對模型的唯一額外要求（`diffusion/cfg.py` 的 Protocol）。
    config = _small()
    model = DiT(config)
    assert model.null_label_index == config.num_classes
    model(torch.randn(1, 1, 28, 28), torch.zeros(1, dtype=torch.int64),
          torch.tensor([model.null_label_index]))


def test_position_embedding_is_a_buffer_not_a_parameter() -> None:
    """位置嵌入是固定的（§4.4），所以不能算進參數量。

    軸向 D 配平的正是參數量；把 196×256 = 50,176 個固定數字算進去，
    配平的目標就偏了 0.4%，而那個數字看起來完全合理。
    """
    model = DiT(_small())
    names = {name for name, _ in model.named_parameters()}
    assert "pos_embed" not in names
    assert any(name == "pos_embed" for name, _ in model.named_buffers())


def test_layernorm_carries_no_affine_parameters() -> None:
    # scale 與 shift 由 adaLN 提供；再留一組可學的 affine 等於同一件事有兩個來源。
    model = DiT(_small())
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            assert module.weight is None and module.bias is None


def test_depth_changes_the_parameter_count_linearly() -> None:
    """Phase 5 任務 2 用 N 當配平的旋鈕，所以每一層的成本必須是固定的。"""
    base = _small()
    counts = [
        sum(p.numel() for p in DiT(replace(base, depth=n)).parameters()) for n in (2, 3, 4)
    ]
    assert counts[1] - counts[0] == counts[2] - counts[1]


# --------------------------------------------------------------------------------------
# 注意力
# --------------------------------------------------------------------------------------


def test_vectorised_attention_matches_the_naive_per_head_loop() -> None:
    torch.manual_seed(0)
    attention = Attention(32, 4)
    x = torch.randn(2, 9, 32)
    assert torch.allclose(attention(x), naive_attention_reference(attention, x), atol=1e-6)


def test_attention_mixes_across_tokens() -> None:
    # 守門：一個只做逐 token 線性變換的實作也會通過上面那條（兩邊都錯得一樣）。
    # 改動一個 token 必須影響到其他 token 的輸出。
    torch.manual_seed(0)
    attention = Attention(32, 4)
    x = torch.randn(1, 9, 32)
    y = x.clone()
    y[0, 0] += 5.0
    out_x, out_y = attention(x), attention(y)
    assert not torch.allclose(out_x[0, 3], out_y[0, 3], atol=1e-5)


def test_attention_rejects_a_width_that_is_not_divisible_by_the_heads() -> None:
    with pytest.raises(ValueError, match="無法被"):
        Attention(30, 4)
