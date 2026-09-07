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
    images, labels, seconds = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=4, batch_size=7,
        gen_seed=123, w=2.0, device="cpu",
    )
    assert images.shape == (40, 1, 28, 28)
    assert images.dtype == torch.uint8
    assert labels.shape == (40,)
    assert seconds >= 0.0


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
    images, labels, seconds = generate_set(
        _NoiseSampler(), sample_shape=(1, 28, 28), n_per_class=2, batch_size=20,
        gen_seed=5, w=2.0, device="cpu",
    )
    cell_id = "ddpm_unet_pixel-ancestral1000-w2.0-s0"
    pt_path, json_path = save_generated(
        cell_id, images, labels, metadata={"note": "test"},
        generation_seconds=seconds, generation_batch=20, root=tmp_path,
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
        generation_seconds=1.5, generation_batch=10, root=tmp_path,
    )
    payload = read_json(json_path)
    assert payload["cell_id"] == cell_id
    assert payload["count"] == 10
    assert payload["per_class"] == [1] * 10
    assert payload["generation_batch"] == 10
    assert payload["generation_seconds"] == 1.5
    # git_commit 是 §2.4 第 3 條的第二道防線：只刪 JSON 卻留著舊影像時能被看出來。
    assert "git_commit" in payload


def test_missing_generated_set_counts_as_stale(tmp_path) -> None:
    assert generated_is_stale("nonexistent-ancestral1000-w2.0-s0", root=tmp_path) is True


def test_save_rejects_non_uint8(tmp_path) -> None:
    with pytest.raises(TypeError):
        save_generated(
            "x-ancestral1000-w2.0-s0", torch.zeros(4, 1, 28, 28), torch.zeros(4, dtype=torch.int64),
            metadata={}, generation_seconds=0.0, generation_batch=4, root=tmp_path,
        )


def test_save_rejects_mismatched_counts(tmp_path) -> None:
    with pytest.raises(ValueError):
        save_generated(
            "x-ancestral1000-w2.0-s0", torch.zeros(4, 1, 28, 28, dtype=torch.uint8),
            torch.zeros(3, dtype=torch.int64),
            metadata={}, generation_seconds=0.0, generation_batch=4, root=tmp_path,
        )


def test_generated_paths_follow_section_3_3(tmp_path) -> None:
    pt_path, json_path = generated_paths("ddpm_dit_pixel-ancestral1000-w5.0-s1", root=tmp_path)
    assert pt_path.name == "ddpm_dit_pixel-ancestral1000-w5.0-s1.pt"
    assert json_path.name == "ddpm_dit_pixel-ancestral1000-w5.0-s1.json"
