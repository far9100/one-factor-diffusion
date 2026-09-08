# 生成集合的儲存、讀回與決定性測試。
"""生成集合是所有指標的輸入，所以它必須是可重現且無損往返的。

決定性那條特別重要：`gen_seed` 現在只依賴模型與訓練種子、不依賴 steps 與 w（§4.8 修訂後），
用意是讓同一個網路的 steps 與 guidance 曲線成為配對比較。若生成不是決定性的，
這個配對就沒有意義。
"""

from __future__ import annotations

import pytest
import torch

from genlab.generate import (
    balanced_labels,
    generate_set,
    generated_is_stale,
    generated_paths,
    load_generated,
    save_generated,
)


class _NoiseSampler:
    """從 generator 抽雜訊當作「樣本」的假取樣器，用來檢驗生成流程本身。"""

    def __call__(self, *, shape, labels, w, generator, device):  # noqa: ANN001
        return torch.randn(shape, generator=generator, device=device) * 0.3


def test_balanced_labels_are_sorted_and_balanced() -> None:
    labels = balanced_labels(3)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9]
    assert torch.bincount(labels, minlength=10).tolist() == [3] * 10


def test_generate_set_shape_and_dtype() -> None:
    images, labels, generation = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=4, batch_size=7,
        gen_seed=123, w=2.0, device="cpu",
    )
    assert images.shape == (40, 1, 28, 28)
    assert images.dtype == torch.uint8
    assert labels.shape == (40,)
    assert generation["generation_seconds"] >= 0.0


def test_generate_set_is_deterministic_for_the_same_seed() -> None:
    def run():
        return generate_set(
            _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=2, batch_size=5,
            gen_seed=999, w=2.0, device="cpu",
        )[0]

    assert torch.equal(run(), run())


def test_generate_set_differs_for_a_different_seed() -> None:
    def run(seed: int):
        return generate_set(
            _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=2, batch_size=5,
            gen_seed=seed, w=2.0, device="cpu",
        )[0]

    assert not torch.equal(run(1), run(2))


def test_batch_size_does_not_change_the_output_on_cpu() -> None:
    """在 CPU 上，分批與一次抽完會得到同一條雜訊序列。

    重要的限制：這只在 CPU 成立。CUDA 的 Philox generator 會把 offset 依執行緒數
    向上取整，所以不同的批次大小會消耗不同的 offset 區間，數值也就不同。
    這正是 §4.6 要求「放不下就減半，並把實際批次記進 metadata」的原因——
    批次大小是這批影像來源的一部分，不是無關的實作細節。
    """
    def run(batch: int):
        return generate_set(
            _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=3, batch_size=batch,
            gen_seed=7, w=2.0, device="cpu",
        )[0]

    assert torch.equal(run(30), run(7))


def test_to_pixels_hook_is_applied() -> None:
    """潛空間模型靠這個 hook 把潛碼 unscale + decode 成像素；clamp 只發生在之後。"""
    calls = []

    def to_pixels(x):  # noqa: ANN001
        calls.append(x.shape)
        return torch.zeros(x.shape[0], 1, 28, 28)

    images, _, _ = generate_set(
        _NoiseSampler(), sample_shape=(4, 7, 7), n_per_class=1, batch_size=10,
        gen_seed=0, w=1.0, device="cpu", to_pixels=to_pixels,
    )
    assert calls and calls[0][1:] == (4, 7, 7)
    assert images.shape == (10, 1, 28, 28)


def test_save_and_load_round_trip(tmp_path) -> None:
    images, labels, generation = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=2, batch_size=20,
        gen_seed=5, w=2.0, device="cpu",
    )
    cell_id = "ddpm_unet_pixel-ancestral1000-w2.0-s0"
    pt_path, json_path = save_generated(
        cell_id, images, labels, metadata={"note": "test"},
        generation=generation, root=tmp_path,
    )
    assert pt_path.exists() and json_path.exists()

    split = load_generated(cell_id, root=tmp_path)
    assert len(split) == 20
    assert split.images.shape == (20, 1, 28, 28)
    assert split.images.dtype == torch.float32
    assert float(split.images.min()) >= -1.0 and float(split.images.max()) <= 1.0
    assert torch.equal(split.labels, labels)

    # 讀回來的浮點影像再量化一次，必須與存下去的 uint8 逐位元相同。
    from genlab.data import to_uint8

    assert torch.equal(to_uint8(split.images), images)


def test_sidecar_records_provenance(tmp_path) -> None:
    from genlab.utils import read_json

    images, labels, _ = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=1, batch_size=10,
        gen_seed=0, w=1.0, device="cpu",
    )
    cell_id = "fm_unet_pixel-euler50-w1.0-s2"
    _, json_path = save_generated(
        cell_id, images, labels, metadata={"k": 1},
        generation={"generation_seconds": 1.5, "generation_batch": 10}, root=tmp_path,
    )
    payload = read_json(json_path)
    assert payload["cell_id"] == cell_id
    assert payload["count"] == 10
    assert payload["per_class"] == [1] * 10
    assert payload["generation"]["generation_batch"] == 10
    assert payload["generation"]["generation_seconds"] == 1.5
    # git_commit 是 §2.4 第 3 條的第二道防線：只刪 JSON 卻留著舊影像時能被看出來。
    assert "git_commit" in payload


def test_missing_generated_set_counts_as_stale(tmp_path) -> None:
    assert generated_is_stale("nonexistent-ancestral1000-w2.0-s0", root=tmp_path) is True


def test_save_rejects_non_uint8(tmp_path) -> None:
    with pytest.raises(TypeError):
        save_generated(
            "x-ancestral1000-w2.0-s0", torch.zeros(4, 1, 28, 28), torch.zeros(4, dtype=torch.int64),
            metadata={}, generation={}, root=tmp_path,
        )


def test_save_rejects_mismatched_counts(tmp_path) -> None:
    with pytest.raises(ValueError):
        save_generated(
            "x-ancestral1000-w2.0-s0", torch.zeros(4, 1, 28, 28, dtype=torch.uint8),
            torch.zeros(3, dtype=torch.int64),
            metadata={}, generation={}, root=tmp_path,
        )


def test_generated_paths_follow_section_3_3(tmp_path) -> None:
    pt_path, json_path = generated_paths("ddpm_dit_pixel-ancestral1000-w5.0-s1", root=tmp_path)
    assert pt_path.name == "ddpm_dit_pixel-ancestral1000-w5.0-s1.pt"
    assert json_path.name == "ddpm_dit_pixel-ancestral1000-w5.0-s1.json"

# --------------------------------------------------------------------------------------
# 量化前的截斷統計（plan.md §4.8 的 generation 區塊）
# --------------------------------------------------------------------------------------


def test_clip_stats_matches_known_values_on_a_synthetic_tensor() -> None:
    from genlab.utils import clip_stats

    # 12 個值，其中 3 個越界超過一個 uint8 階（-1.5、1.25、-2.0）。
    # 邊界值 ±1.0 不算：它們量化後正好是 0 與 255，沒有任何資訊損失。
    x = torch.tensor([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.25, 0.25, -2.0, 0.1, -0.9, 0.99])
    stats = clip_stats(x)
    assert stats["clip_fraction"] == pytest.approx(3 / 12)
    assert stats["max_abs"] == pytest.approx(2.0)
    assert stats["nonfinite_count"] == 0


def test_clip_stats_ignores_excursions_smaller_than_one_uint8_step() -> None:
    """門檻是「越界超過一個 uint8 階」，不是「越界」（§4.8）。

    這條測試是那個定義唯一的守門人。MNIST 的黑色背景正好坐在 −1.0 上，模型輸出在它
    附近抖動，用 |v| > 1 當門檻的話，這裡的 -1.002 會被算成「截斷」——但它量化後
    與 -1.0 是同一個 uint8 值，clamp 什麼也沒丟。實測整張圖有 43–66% 的像素屬於
    這一類，足以把真正的截斷完全淹沒。
    """
    from genlab.utils import ClipStats, clip_stats

    step = ClipStats.UINT8_STEP  # 2/255 ≈ 0.00784
    x = torch.tensor([
        -1.0 - step / 4,   # 遠小於一階：量化後不變，不算
        1.0 + step / 2,    # 仍在一階之內，不算
        -1.0 - step * 0.99,  # 就差一點點，不算
        1.0 + step * 2,    # 超過一階，算
    ])
    stats = clip_stats(x)
    assert stats["clip_fraction"] == pytest.approx(1 / 4)
    # 這四個值全部都「落在 [-1, 1] 之外」，舊定義會給 4/4。
    assert float(((x.abs() > 1.0).float().mean())) == pytest.approx(1.0)


def test_clip_stats_counts_nonfinite_and_keeps_them_out_of_max_abs() -> None:
    from genlab.utils import clip_stats

    # 一個 inf 若混進 max_abs，就會把其餘所有資訊蓋掉——非有限值必須單獨計數。
    x = torch.tensor([0.5, float("nan"), 1.5, float("inf"), -0.25])
    stats = clip_stats(x)
    assert stats["nonfinite_count"] == 2
    assert stats["max_abs"] == pytest.approx(1.5)


def test_clip_stats_accumulate_across_batches() -> None:
    """分批累積必須與一次算完相同：生成是分批的，只取最後一批會少算。"""
    from genlab.utils import ClipStats, clip_stats

    torch.manual_seed(0)
    whole = torch.randn(97, 3) * 0.8
    acc = ClipStats()
    for start in range(0, whole.shape[0], 10):
        acc.update(whole[start : start + 10])
    assert acc.as_dict() == pytest.approx(clip_stats(whole))


def test_generation_block_has_every_field_of_the_addendum() -> None:
    _, _, generation = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=1, batch_size=4,
        gen_seed=0, w=1.0, device="cpu",
    )
    assert set(generation) == {
        "generation_seconds",
        "generation_seconds_per_image",
        "generation_batch",
        "clip_fraction",
        "max_abs",
        "nonfinite_count",
        "peak_vram_bytes",
    }
    # CPU 上沒有顯存可量，欄位存在但是 None——不是 0，那會被誤讀成「量到了 0 位元組」。
    assert generation["peak_vram_bytes"] is None
    assert generation["generation_batch"] == 4
def test_on_batch_reports_progress_up_to_the_total() -> None:
    """進度回呼逐批回報，最後一次必須剛好是總數。

    軸向 D 的 ancestral-1000 生成要跑一個多小時；沒有這個回呼，輸出檔在整段期間
    是空的，「還在跑」與「卡死了」看起來一模一樣（見 `-58`）。
    回報的數字要能直接拿來估總時間，所以它必須是**累計**的張數而不是批次序號。
    """
    seen: list[tuple[int, int, float]] = []

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return torch.zeros(shape)

    n_per_class, batch_size = 3, 7
    images, _, _ = generate_set(
        sampler,
        sample_shape=(1, 28, 28),
        n_per_class=n_per_class,
        batch_size=batch_size,
        gen_seed=0,
        w=1.0,
        device="cpu",
        on_batch=lambda done, total, seconds: seen.append((done, total, seconds)),
    )

    total = n_per_class * 10
    assert [done for done, _, _ in seen] == list(range(batch_size, total, batch_size)) + [total]
    assert all(reported == total for _, reported, _ in seen)
    # 秒數是累計的，所以不遞減。
    assert seen == sorted(seen, key=lambda row: row[2])
    assert images.shape[0] == total


def test_on_batch_is_optional() -> None:
    # 預設不回報：測試與冒煙都會呼叫 generate_set，噪音會蓋掉真正的失敗訊息。
    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        return torch.zeros(shape)

    images, _, _ = generate_set(
        sampler, sample_shape=(1, 28, 28), n_per_class=1, batch_size=4,
        gen_seed=0, w=1.0, device="cpu",
    )
    assert images.shape[0] == 10
