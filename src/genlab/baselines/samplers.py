# Phase 8 的一次前向取樣器：direct（GAN）、prior（VAE 與 C-link）、gauss／gmm（事後密度）（plan.md §4.6）。
"""四個取樣器都符合 `generate.SamplerFn` 的介面 `(shape, labels, w, generator, device) -> Tensor`，
所以 `generate_set` 對它們與對 DDIM 一視同仁：計時包住整個呼叫（解碼器或生成器就是那 1 次
NFE），`to_pixels` 與 uint8 量化在它們之後才發生。第三個引數對擴散取樣器是 w，
對這裡的取樣器是旋鈕值：`prior` 的 τ、`direct` 的 ψ；`gauss`／`gmm` 沒有旋鈕。

配對（§4.6、§4.8）是設計的重點：同一個 `gen_seed` 在不同旋鈕值下要給出逐張配對的影像，
曲線上的點對點差異才不會混進蒙地卡羅噪音。`prior` 用同一批 ε 乘不同的 τ；`direct` 用同一批
均勻亂數 u 經截斷常態的反 CDF 反解到不同的 ψ——Brock et al. 2019 用的是重抽樣，
重抽樣會讓每個 ψ 消耗不同數量的亂數，配對就斷了。
"""

from __future__ import annotations

import math
from typing import Callable, Protocol

import torch
from torch import Tensor


class Density(Protocol):
    """`gauss`／`gmm` 取樣器要的事後密度：給標籤抽潛碼。"""

    def sample(self, labels: Tensor, *, generator: torch.Generator) -> Tensor: ...


# u 夾在 [ε, 1 − ε]：erfinv(±1) = ±∞，而 `torch.rand` 可以抽到恰好 0。
# 2⁻²⁴ 是 float32 在 1 附近的間距，夾了之後 ψ = ∞ 的樣本最遠約 5.3 個標準差。
U_EPS = 2.0**-24


def truncated_normal_from_uniform(u: Tensor, psi: float) -> Tensor:
    """把均勻亂數 u ∈ (0, 1) 映成「標準常態截斷到 |z| ≤ ψ」的樣本（Brock et al. 2019 的截斷技巧）。

    z = √2 · erfinv((2u − 1) · erf(ψ / √2))。u 是截斷分布的 CDF 值：erf(ψ/√2) 是 [−ψ, ψ] 內的
    機率質量，(2u − 1) 乘上它就落在截斷後的 CDF 範圍裡，再用標準常態的反 CDF 反解。
    ψ = ∞ 時 erf(∞) = 1，同一條式子就是標準常態的反 CDF，所以 ψ = ∞ 與有限的 ψ 走同一條路，
    同一個 u 在任何 ψ 下符號相同、|z| 隨 ψ 單調——這就是跨 ψ 配對的來源。

    計算在 float64 進行再轉回 u 的 dtype：erfinv 在引數接近 ±1 時斜率極大，float32 的
    捨入會讓 ψ = ∞ 的尾端樣本失真。最後對有限的 ψ 夾一次 [−ψ, ψ]，把浮點誤差造成的
    1e-7 越界收掉，讓 |z| ≤ ψ 是精確的性質而不是近似的。
    """
    if psi <= 0 or math.isnan(psi):
        raise ValueError(f"截斷閾值 ψ 必須是正數或無限大，收到 {psi!r}")
    u64 = u.to(torch.float64).clamp(U_EPS, 1.0 - U_EPS)
    mass = 1.0 if math.isinf(psi) else math.erf(psi / math.sqrt(2.0))
    z = math.sqrt(2.0) * torch.erfinv((2.0 * u64 - 1.0) * mass)
    if not math.isinf(psi):
        z = z.clamp(-psi, psi)
    return z.to(u.dtype)


def unit_to_signed(x: Tensor) -> Tensor:
    """[0, 1] → [−1, 1]。輸出落在 [0, 1] 的模型（VAE 的解碼器均值、F0 的 sigmoid）在量化前經過這一步（§4.6）。

    `to_uint8` 假設 [−1, 1]；把 [0, 1] 直接餵進去會得到半亮度、全部 ≥ 128 的影像，
    而且 `clip_fraction` 會是 0、沒有任何錯誤訊息。轉換放在 `generate_set` 的 `to_pixels`
    鉤子裡，而不是改 `to_uint8`：整條管線只有一個值域慣例。
    """
    return x * 2.0 - 1.0


def prior_sampler(decode: Callable[[Tensor, Tensor], Tensor]):
    """`prior`：z = τ · ε，ε ~ N(0, I) 從 generator 抽，`decode(z, labels)` 一次（§4.6）。

    `shape` 是 (n, *潛碼形狀)：VAE 是 (n, d_z)，C-link 是自編碼器的潛碼（MNIST (n, 4, 7, 7)、CIFAR-10 主資料集 (n, 12, 8, 8)）；取樣器不需要知道
    自己在哪個空間，形狀由 `registry` 經 `generate_set` 的 `sample_shape` 傳進來。
    同一個 seed 在 τ = 0.5 與 τ = 1 抽到的是同一批 ε，影像逐張配對。
    """

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        if w < 0 or math.isinf(w) or math.isnan(w):
            raise ValueError(f"先驗溫度 τ 必須是有限的非負數，收到 {w!r}")
        eps = torch.randn(shape, generator=generator, device=device)
        return decode(w * eps, labels)

    return sampler


def direct_sampler(generator_net: Callable[[Tensor, Tensor], Tensor], *, z_distribution: str = "normal"):
    """`direct`：一次生成器前向 G(z, y)。旋鈕 ψ 是截斷閾值（§4.6）。

    `z_distribution = "uniform"` 是 F0 的 U[−1, 1]（Mirza & Osindero 2014）：均勻分布沒有
    「截斷」可言，所以只接受 ψ = ∞；給有限的 ψ 會報錯，而不是安靜地忽略旋鈕。
    """

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        if z_distribution == "uniform":
            if not math.isinf(w):
                raise ValueError("均勻分布的 z 沒有截斷可言（F0 只在 ψ = ∞ 評估），收到 ψ = " + repr(w))
            z = torch.rand(shape, generator=generator, device=device) * 2.0 - 1.0
        elif z_distribution == "normal":
            u = torch.rand(shape, generator=generator, device=device)
            z = truncated_normal_from_uniform(u, w)
        else:
            raise ValueError(f"未知的 z 分布 {z_distribution!r}")
        return generator_net(z, labels)

    return sampler


def density_sampler(decode: Callable[[Tensor, Tensor], Tensor], density: Density):
    """`gauss`／`gmm`：從擬合好的事後密度抽潛碼再解碼一次（Ghosh et al. 2020 的事後密度估計）。

    這兩個取樣器沒有旋鈕：cell id 裡的 `tau1.0` 只是為了讓文法只有一種形狀，所以這裡
    要求旋鈕值恰為 1.0，其他值一律拒絕——否則 `gmm1-tau0.7` 會生成與 `gmm1-tau1.0`
    完全相同的影像而沒有任何警告。它們的樣本與 `prior` 的**不**配對（不同的亂數路徑），
    sidecar 記下這一點。
    """

    def sampler(*, shape, labels, w, generator, device):  # noqa: ANN001
        if w != 1.0:
            raise ValueError(f"gauss／gmm 取樣器沒有旋鈕，id 裡的 tau 必須是 1.0（佔位），收到 {w!r}")
        z = density.sample(labels, generator=generator)
        if tuple(z.shape) != tuple(shape):
            raise ValueError(f"事後密度抽出的潛碼形狀 {tuple(z.shape)} 與要求的 {tuple(shape)} 不符")
        return decode(z.to(device), labels)

    return sampler


__all__ = [
    "Density",
    "U_EPS",
    "density_sampler",
    "direct_sampler",
    "prior_sampler",
    "truncated_normal_from_uniform",
    "unit_to_signed",
]
