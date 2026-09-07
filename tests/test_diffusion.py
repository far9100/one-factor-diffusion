# 雜訊排程、DDPM 損失與取樣、以及 classifier-free guidance 的測試。
"""這些是整個專案數學上最容易寫錯、而錯了又最難察覺的地方。

排程的索引錯位不會讓形狀不對，只會讓樣本糊掉；guidance 的方向弄反會讓大 w
變成「更不像那個類別」；ᾱ 的邊界值弄錯會讓最後一步加上本不該有的雜訊。
所以每一條都拿封閉式或獨立算兩次的結果來比對，而不是只檢查形狀。
"""

from __future__ import annotations

import pytest
import torch

from genlab.config import ScheduleConfig
from genlab.diffusion.cfg import guided_prediction
from genlab.diffusion.ddpm import ancestral_sample, ddpm_loss
from genlab.diffusion.schedule import NoiseSchedule


# --------------------------------------------------------------------------------------
# 排程
# --------------------------------------------------------------------------------------


def test_alpha_bar_is_strictly_decreasing_and_starts_at_one_minus_beta_0() -> None:
    s = NoiseSchedule()
    assert float(s.alphas_cumprod[0]) == pytest.approx(1.0 - float(s.betas[0]), rel=1e-6)
    diffs = s.alphas_cumprod[1:] - s.alphas_cumprod[:-1]
    assert bool((diffs < 0).all()), "ᾱ 必須嚴格遞減"


def test_alpha_bar_prev_starts_at_one() -> None:
    # ᾱ_{−1} = 1 不是形式補洞：它讓 β̃_0 = 0，也讓 DDIM 最後一步的 ᾱ_prev 良定義。
    s = NoiseSchedule()
    assert float(s.alphas_cumprod_prev[0]) == 1.0
    assert torch.allclose(s.alphas_cumprod_prev[1:], s.alphas_cumprod[:-1])


def test_posterior_variance_is_non_negative_and_zero_at_t0() -> None:
    s = NoiseSchedule()
    assert bool((s.posterior_variance >= 0).all())
    assert float(s.posterior_variance[0]) == pytest.approx(0.0, abs=1e-12)


def test_forward_process_actually_reaches_noise() -> None:
    """協定的 T = 1000 下，x_T 幾乎不含訊號。"""
    s = NoiseSchedule()
    assert float(s.sqrt_alphas_cumprod[-1]) < 0.01
    assert float(s.sqrt_one_minus_alphas_cumprod[-1]) > 0.99


def test_smoke_schedule_also_reaches_noise() -> None:
    """T = 50 但端點依 §4.3 縮放後，√ᾱ_T 仍在 3e-3 量級。

    若端點不縮放，√ᾱ_T ≈ 0.78，x_T 還留著大部分訊號，
    反向過程從 N(0, I) 起跑就與訓練邊際嚴重不匹配，排程索引寫錯也會通過測試。
    """
    scaled = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    assert float(scaled.sqrt_alphas_cumprod[-1]) < 0.01

    unscaled = NoiseSchedule(ScheduleConfig(num_timesteps=50))
    assert float(unscaled.sqrt_alphas_cumprod[-1]) > 0.7  # 這就是不縮放時的病態情形


@pytest.mark.parametrize("step", [0, 1, 499, 999])
def test_q_sample_matches_the_closed_form(step: int) -> None:
    s = NoiseSchedule()
    torch.manual_seed(0)
    x0 = torch.randn(3, 1, 28, 28)
    eps = torch.randn(3, 1, 28, 28)
    t = torch.full((3,), step, dtype=torch.int64)

    expected = s.sqrt_alphas_cumprod[step] * x0 + s.sqrt_one_minus_alphas_cumprod[step] * eps
    assert torch.allclose(s.q_sample(x0, t, eps), expected, atol=1e-6)


def test_predict_x0_inverts_q_sample() -> None:
    s = NoiseSchedule()
    torch.manual_seed(0)
    x0 = torch.randn(4, 1, 28, 28)
    eps = torch.randn(4, 1, 28, 28)
    t = torch.tensor([0, 10, 500, 900])
    x_t = s.q_sample(x0, t, eps)
    assert torch.allclose(s.predict_x0_from_eps(x_t, t, eps), x0, atol=1e-3)


def test_posterior_mean_is_exact_when_x0_is_known() -> None:
    """後驗均值必須等於獨立算出的封閉式係數組合。"""
    s = NoiseSchedule()
    torch.manual_seed(0)
    x0 = torch.randn(2, 1, 8, 8)
    x_t = torch.randn(2, 1, 8, 8)
    step = 250
    t = torch.full((2,), step, dtype=torch.int64)

    ab = s.alphas_cumprod[step]
    ab_prev = s.alphas_cumprod_prev[step]
    beta = s.betas[step]
    alpha = s.alphas[step]
    expected = (beta * ab_prev.sqrt() / (1 - ab)) * x0 + ((1 - ab_prev) * alpha.sqrt() / (1 - ab)) * x_t

    mean, _ = s.posterior(x0, x_t, t)
    assert torch.allclose(mean, expected, atol=1e-5)


def test_sample_timesteps_covers_the_range_and_is_seeded() -> None:
    s = NoiseSchedule()
    a = s.sample_timesteps(2000, torch.Generator().manual_seed(0), "cpu")
    b = s.sample_timesteps(2000, torch.Generator().manual_seed(0), "cpu")
    assert torch.equal(a, b)
    assert int(a.min()) >= 0 and int(a.max()) <= 999
    assert a.dtype == torch.int64


# --------------------------------------------------------------------------------------
# classifier-free guidance
# --------------------------------------------------------------------------------------


class _StubModel:
    """把條件輸入直接編碼進輸出的假模型，使 guidance 的組合可以逐元素驗證。"""

    null_label_index = 10

    def __init__(self) -> None:
        self.calls = 0
        self.seen_batches: list[int] = []

    def __call__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.seen_batches.append(int(x.shape[0]))
        # 讓輸出同時依賴 x 與 y，且條件與無條件明顯不同。
        return x + y.reshape(-1, 1, 1, 1).to(x.dtype)


def test_guidance_at_w_one_is_the_conditional_forward() -> None:
    model = _StubModel()
    x = torch.randn(2, 1, 4, 4)
    t = torch.zeros(2, dtype=torch.int64)
    y = torch.tensor([3, 7])

    out = guided_prediction(model, x, t, y, w=1.0)
    assert torch.allclose(out, x + y.reshape(-1, 1, 1, 1).float())
    # w = 1 只做一次條件前向，批次沒有加倍——這就是 NFE 公式的來源。
    assert model.seen_batches == [2]


def test_guidance_at_w_zero_is_the_unconditional_forward() -> None:
    model = _StubModel()
    x = torch.randn(2, 1, 4, 4)
    t = torch.zeros(2, dtype=torch.int64)
    y = torch.tensor([3, 7])

    out = guided_prediction(model, x, t, y, w=0.0)
    assert torch.allclose(out, x + float(model.null_label_index))


def test_guidance_at_w_three_matches_two_separate_passes() -> None:
    model = _StubModel()
    x = torch.randn(2, 1, 4, 4)
    t = torch.zeros(2, dtype=torch.int64)
    y = torch.tensor([3, 7])
    null = torch.full_like(y, model.null_label_index)

    out_c = model(x, t, y)
    out_u = model(x, t, null)
    expected = out_u + 3.0 * (out_c - out_u)

    assert torch.allclose(guided_prediction(model, x, t, y, w=3.0), expected, atol=1e-6)


def test_guidance_uses_one_doubled_forward_not_two_calls() -> None:
    model = _StubModel()
    guided_prediction(model, torch.randn(4, 1, 4, 4), torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int64), w=2.0)
    assert model.calls == 1
    assert model.seen_batches == [8]


def test_guidance_works_with_a_real_unet() -> None:
    from genlab.config import UNetConfig
    from genlab.nn.unet import UNet

    torch.manual_seed(0)
    net = UNet(UNetConfig(base_channels=8, time_embed_dim=16)).eval()
    torch.nn.init.normal_(net.out_conv.weight, std=0.05)

    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([5, 5])
    y = torch.tensor([1, 2])
    with torch.no_grad():
        out_c = net(x, t, y)
        out_u = net(x, t, torch.full_like(y, net.null_label_index))
        guided = guided_prediction(net, x, t, y, w=2.5)
    assert torch.allclose(guided, out_u + 2.5 * (out_c - out_u), atol=1e-5)


# --------------------------------------------------------------------------------------
# DDPM 損失與取樣
# --------------------------------------------------------------------------------------


def test_ddpm_loss_is_zero_for_an_oracle_model() -> None:
    """能完美預測 ε 的模型，損失恰為 0——確認損失比對的是雜訊而不是別的東西。"""

    class Oracle:
        null_label_index = 10

        def __init__(self, schedule: NoiseSchedule, x0: torch.Tensor, noise: torch.Tensor) -> None:
            self.noise = noise

        def __call__(self, x_t, t, y):  # noqa: ANN001
            return self.noise

    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    x0 = torch.randn(4, 1, 28, 28)
    y = torch.zeros(4, dtype=torch.int64)

    # 先用同一個 generator 走一遍，取得損失內部會抽到的 t 與 ε。
    g = torch.Generator().manual_seed(0)
    t = s.sample_timesteps(4, g, "cpu")
    noise = torch.randn(x0.shape, generator=g, device="cpu")
    del t

    oracle = Oracle(s, x0, noise)
    loss = ddpm_loss(oracle, x0, y, s, torch.Generator().manual_seed(0))
    assert float(loss) == pytest.approx(0.0, abs=1e-12)


def test_ddpm_loss_is_deterministic_for_the_same_generator() -> None:
    from genlab.config import UNetConfig
    from genlab.nn.unet import UNet

    torch.manual_seed(0)
    net = UNet(UNetConfig(base_channels=8, time_embed_dim=16))
    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    x0 = torch.randn(4, 1, 28, 28)
    y = torch.randint(0, 10, (4,))

    a = ddpm_loss(net, x0, y, s, torch.Generator().manual_seed(7))
    b = ddpm_loss(net, x0, y, s, torch.Generator().manual_seed(7))
    assert float(a.detach()) == float(b.detach())


def test_ancestral_sample_shape_and_determinism() -> None:
    from genlab.config import UNetConfig
    from genlab.nn.unet import UNet

    torch.manual_seed(0)
    net = UNet(UNetConfig(base_channels=8, time_embed_dim=16)).eval()
    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    y = torch.tensor([0, 5, 9])

    def run() -> torch.Tensor:
        return ancestral_sample(
            net, s, (3, 1, 28, 28), y, w=2.0, generator=torch.Generator().manual_seed(3), device="cpu"
        )

    out = run()
    assert out.shape == (3, 1, 28, 28)
    assert torch.isfinite(out).all()
    assert torch.equal(out, run())


def test_ancestral_sample_does_not_clamp_its_output() -> None:
    """取樣器不 clamp（§4.6）：對潛空間取樣器來說輸出是潛碼，clamp 會截斷三成座標。"""

    class Bias:
        """恆定回傳很大的 ε，使 x̂_0 遠離 [-1, 1]。"""

        null_label_index = 10

        def __call__(self, x, t, y):  # noqa: ANN001
            return torch.full_like(x, 25.0)

    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    out = ancestral_sample(
        Bias(), s, (2, 1, 8, 8), torch.zeros(2, dtype=torch.int64),
        w=1.0, generator=torch.Generator().manual_seed(0), device="cpu",
    )
    assert float(out.abs().max()) > 1.0, "取樣器不應該把輸出夾在 [-1, 1]"


def test_ancestral_sample_accepts_an_explicit_initial_tensor() -> None:
    class Zero:
        null_label_index = 10

        def __call__(self, x, t, y):  # noqa: ANN001
            return torch.zeros_like(x)

    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    x_init = torch.randn(2, 1, 8, 8)
    out = ancestral_sample(
        Zero(), s, (2, 1, 8, 8), torch.zeros(2, dtype=torch.int64),
        w=1.0, generator=torch.Generator().manual_seed(0), device="cpu", x_init=x_init,
    )
    assert out.shape == x_init.shape


def test_ancestral_sample_rejects_mismatched_label_count() -> None:
    class Zero:
        null_label_index = 10

        def __call__(self, x, t, y):  # noqa: ANN001
            return torch.zeros_like(x)

    s = NoiseSchedule(ScheduleConfig.for_timesteps(50))
    with pytest.raises(ValueError):
        ancestral_sample(
            Zero(), s, (2, 1, 8, 8), torch.zeros(3, dtype=torch.int64),
            w=1.0, generator=torch.Generator().manual_seed(0), device="cpu",
        )


def test_schedule_rejects_beta_at_or_above_one() -> None:
    """β ≥ 1 會讓 α ≤ 0、ᾱ 的連乘變號、√ᾱ 成為 NaN，而且沒有任何錯誤訊息。

    §4.3 的縮放規則 0.02·(1000/T) 在 T = 20 時剛好到 1.0、T = 10 時是 2.0，
    所以這個護欄不是假想的情況。
    """
    with pytest.raises(ValueError, match="β"):
        NoiseSchedule(ScheduleConfig(num_timesteps=10, beta_start=0.01, beta_end=2.0))


def test_for_timesteps_caps_beta_below_one() -> None:
    tiny = ScheduleConfig.for_timesteps(10)
    assert tiny.beta_end < 1.0
    # 被夾住之後仍必須能建出一個有限的排程。
    schedule = NoiseSchedule(tiny)
    assert torch.isfinite(schedule.alphas_cumprod).all()
    assert bool((schedule.alphas_cumprod > 0).all())
