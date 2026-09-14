# `reference.py --blur` 的高斯模糊的測試（plan.md §4.8；CHANGELOG 2026-09-14-27）。
"""模糊參考只有一個自寫的運算，這裡對它釘已知答案：σ = 0 原樣回傳；黑底上一個白點模糊後，
質量守恆、中心值等於一維權重中心值的平方、上下左右對稱、沒有負值；σ 越大中心越暗。
"""

from __future__ import annotations

import math

import pytest
import torch

from conftest import load_script

reference = load_script("reference")


def _impulse() -> torch.Tensor:
    images = torch.full((2, 1, 28, 28), -1.0)
    images[:, :, 14, 14] = 1.0
    return images


def test_zero_sigma_returns_the_images_unchanged() -> None:
    images = _impulse()
    assert torch.equal(reference.gaussian_blur(images, 0.0), images)


def test_blurred_impulse_matches_the_kernel() -> None:
    sigma = 1.0
    unit = (reference.gaussian_blur(_impulse(), sigma) + 1.0) * 0.5
    radius = math.ceil(3 * sigma)
    weights = torch.exp(-torch.arange(-radius, radius + 1, dtype=torch.float32).pow(2) / (2 * sigma * sigma))
    center = float((weights / weights.sum())[radius]) ** 2
    assert float(unit[0].sum()) == pytest.approx(1.0, abs=1e-5)
    assert float(unit[0, 0, 14, 14]) == pytest.approx(center, rel=1e-5)
    assert torch.allclose(unit[0, 0, 14, 13], unit[0, 0, 14, 15]) and torch.allclose(unit[0, 0, 13, 14], unit[0, 0, 15, 14])
    assert bool((unit >= 0).all())
    wider = (reference.gaussian_blur(_impulse(), 2.0) + 1.0) * 0.5
    assert float(wider[0, 0, 14, 14]) < float(unit[0, 0, 14, 14])


def test_blur_sigmas_are_the_recorded_grid() -> None:
    assert reference.BLUR_SIGMAS == (0.5, 1.0, 1.5, 2.0)
