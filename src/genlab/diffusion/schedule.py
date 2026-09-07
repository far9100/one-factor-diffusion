# 雜訊排程：前向過程的所有預算量，以及後驗的係數。
"""線性 β 排程與由它導出的一切（plan.md §4.3）。

擴散的前向過程把資料逐步推向純雜訊：
    q(x_t | x_{t-1}) = N(√(1−β_t)·x_{t-1}, β_t·I)
把 t 步連乘起來會得到一個封閉式，於是不必真的跑 t 次就能直接跳到任意時間步：
    q(x_t | x_0) = N(√ᾱ_t·x_0, (1−ᾱ_t)·I),   ᾱ_t = Π_{s≤t}(1−β_s)
這就是 `q_sample`，也是訓練能隨機抽 t 的原因——沒有它，每個訓練樣本都得從頭模擬。

反向過程要用到的是後驗 q(x_{t-1} | x_t, x_0)，它同樣有封閉式，
均值是 x_0 與 x_t 的線性組合、變異數是 β̃_t = β_t(1−ᾱ_{t−1})/(1−ᾱ_t)。
所有係數都預先算好存成張量，取樣時只做索引。

索引約定：t 從 0 到 T−1，且 ᾱ_{−1} := 1。後者不是形式上的補洞——
它讓 β̃_0 = 0，與「t > 0 才加雜訊」一致，也讓 DDIM 最後一步的 ᾱ_prev 良定義。
"""

from __future__ import annotations

import torch
from torch import Tensor

from genlab.config import ScheduleConfig


class NoiseSchedule:
    """預先算好的排程量。所有張量形狀都是 (T,)。"""

    def __init__(self, config: ScheduleConfig | None = None, device: torch.device | str = "cpu") -> None:
        cfg = config if config is not None else ScheduleConfig()
        self.config = cfg
        self.num_timesteps = cfg.num_timesteps

        betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.num_timesteps, dtype=torch.float64)
        # β 必須落在 (0, 1)。β ≥ 1 會讓 α ≤ 0，ᾱ 的連乘變號，√ᾱ 成為 NaN——
        # 而 NaN 會一路傳到樣本上卻沒有任何錯誤訊息。寧可在這裡就停下來。
        if not bool(((betas > 0) & (betas < 1)).all()):
            raise ValueError(
                f"β 必須落在 (0, 1)，實際範圍是 [{float(betas.min()):.4g}, {float(betas.max()):.4g}]；"
                f"T = {cfg.num_timesteps} 時 §4.3 的縮放規則可能把上端推過 1"
            )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # ᾱ_{t−1}，其中 ᾱ_{−1} = 1。
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        # 後驗變異數 β̃_t = β_t(1−ᾱ_{t−1})/(1−ᾱ_t)。t = 0 時分子為 0，所以 β̃_0 = 0。
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # 後驗均值 = coef_x0·x_0 + coef_xt·x_t
        posterior_coef_x0 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_coef_xt = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        # 排程本身在 float64 下建立以避免連乘的累積誤差（ᾱ_T 會小到 1e-5 量級），
        # 之後再降到 float32 供網路使用。
        def to32(x: Tensor) -> Tensor:
            return x.to(dtype=torch.float32, device=device)

        self.betas = to32(betas)
        self.alphas = to32(alphas)
        self.alphas_cumprod = to32(alphas_cumprod)
        self.alphas_cumprod_prev = to32(alphas_cumprod_prev)
        self.sqrt_alphas_cumprod = to32(torch.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to32(torch.sqrt(1.0 - alphas_cumprod))
        self.posterior_variance = to32(posterior_variance)
        self.posterior_log_variance = to32(torch.log(posterior_variance.clamp_min(1e-20)))
        self.posterior_coef_x0 = to32(posterior_coef_x0)
        self.posterior_coef_xt = to32(posterior_coef_xt)
        self.device = torch.device(device)

    def to(self, device: torch.device | str) -> "NoiseSchedule":
        return NoiseSchedule(self.config, device=device)

    # ----------------------------------------------------------------------------------
    # 取值
    # ----------------------------------------------------------------------------------

    @staticmethod
    def _gather(values: Tensor, t: Tensor, ndim: int) -> Tensor:
        """依時間步取值，並補上尾端的維度以便與 (B, C, H, W) 廣播。"""
        out = values.to(t.device).gather(0, t.reshape(-1))
        return out.reshape(-1, *([1] * (ndim - 1)))

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """前向過程的封閉式：x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε。

        `noise` 一定由呼叫端傳入而不在這裡抽，因為訓練的損失要拿同一個 ε 當目標；
        在函式內部自己抽會讓兩者對不上，而且那種錯誤只會表現成「訓練不收斂」。
        """
        a = self._gather(self.sqrt_alphas_cumprod, t, x0.ndim)
        b = self._gather(self.sqrt_one_minus_alphas_cumprod, t, x0.ndim)
        return a * x0 + b * noise

    def predict_x0_from_eps(self, x_t: Tensor, t: Tensor, eps: Tensor) -> Tensor:
        """把 ε 的預測換算回 x̂_0。

        由 x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε 反解即可。注意 1/√ᾱ_t 在 t 接近 T 時會很大
        （T = 1000 的協定下最大約 158），所以 ε 的小誤差在此被大幅放大——
        這正是高 guidance 權重下樣本容易失控的原因。§4.6 規定不對 x̂_0 做 clip，
        所以這個放大會如實傳到下一步。
        """
        a = self._gather(self.sqrt_alphas_cumprod, t, x_t.ndim)
        b = self._gather(self.sqrt_one_minus_alphas_cumprod, t, x_t.ndim)
        return (x_t - b * eps) / a

    def posterior(self, x0: Tensor, x_t: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """後驗 q(x_{t−1} | x_t, x_0) 的均值與變異數。"""
        mean = self._gather(self.posterior_coef_x0, t, x0.ndim) * x0 + self._gather(
            self.posterior_coef_xt, t, x_t.ndim
        ) * x_t
        variance = self._gather(self.posterior_variance, t, x_t.ndim)
        return mean, variance

    def sample_timesteps(self, n: int, generator: torch.Generator, device: torch.device | str) -> Tensor:
        """訓練時從 0..T−1 均勻抽時間步（§4.3）。"""
        return torch.randint(
            0, self.num_timesteps, (n,), generator=generator, device=device, dtype=torch.int64
        )


__all__ = ["NoiseSchedule"]
