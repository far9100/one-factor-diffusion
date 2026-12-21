# 模型登錄表的測試（plan.md §3.2、§4.8；Phase 8 任務 1(e)）。
"""登錄表是各支腳本共用的「這個模型是什麼」。它錯了不會報錯，只會讓某支腳本安靜地建錯網路。

所以這裡釘的是**一致性**而不是數字：每個矩陣認得的名字登錄表都認得；spec 允許的取樣器
就是 §4.8 那張 axis 表允許的；四個擴散模型經登錄表建出來的網路與 Phase 6 的腳本
直接建的逐鍵相同（否則 Phase 6 的 checkpoint 載不進去）；C-link 的三個種子都對到
同一個 `ae_s0.pt`；變體只換它宣告要換的那一個設定區塊。

最後一組測試把 C-link 的一次前向路徑（prior／gauss／gmm）在一個未訓練的自編碼器上
走一遍：那是 Phase 8 任務 1(g) 在真實 checkpoint 上驗收過的路徑，這裡在 CPU 上確認形狀與紀錄。
"""

from __future__ import annotations

import pytest
import torch

from genlab import registry
from genlab.config import default_profile, replace, smoke_profile
from genlab.data import Split
from genlab.diffusion.latent import LatentWrapper
from genlab.eval.efficiency import parameter_count
from genlab.matrix import (
    AXIS_BY_MODEL_SAMPLER,
    DIFFUSION_MODELS,
    MODELS,
    ONE_SHOT_SAMPLERS,
    SAMPLERS,
    VARIANTS,
    Cell,
    base_model,
    known_models,
)
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.dit import DiT
from genlab.nn.unet import UNet
from genlab.utils import ABLATION_TRAIN_DIR, TRAIN_RESULTS_DIR


# --------------------------------------------------------------------------------------
# 涵蓋與一致性
# --------------------------------------------------------------------------------------


def test_every_known_model_has_a_spec() -> None:
    """矩陣認得的每個名字（八個模型加所有變體）登錄表都要答得出來。"""
    for name in known_models():
        spec = registry.spec(name)
        assert spec.name == name
        assert spec.family in ("diffusion", "vae", "gan", "ae_prior")
        assert spec.space in ("pixel", "latent")
        assert spec.pixel_transform in ("identity", "decode_latent", "unit_to_signed")


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="未知模型"):
        registry.spec("ddpm_vae_pixel")
    with pytest.raises(ValueError):
        registry.config_for("ddpm_vae_pixel", default_profile())


def test_training_loss_matches_drop_labels_then_the_objective_loss() -> None:
    """`registry.training_loss_fn` 是 `train.py` 與 `train_cost.py` 共用的損失（Phase 10），必須與手寫的組法一致。

    同一個 generator 狀態下，像素 ε、速度、潛空間三種擴散模型與 VAE 的損失，都與手寫的組法（先 `drop_labels`、再呼叫各自的損失函式）逐位元相同：
    generator 的使用順序沒變，同一個種子的訓練軌跡就沒變，既有的 checkpoint 仍是這個程式訓練出來的。
    """
    from genlab.baselines.vae import negative_elbo_loss_fn
    from genlab.diffusion.cfg import drop_labels
    from genlab.diffusion.ddpm import ddpm_loss
    from genlab.diffusion.flow import flow_loss
    from genlab.diffusion.latent import latent_loss_fn
    from genlab.diffusion.schedule import NoiseSchedule

    profile = smoke_profile()
    schedule = NoiseSchedule(profile.schedule)
    p_uncond, null_index = profile.train.p_uncond, profile.unet.num_classes
    images = torch.rand((6, 1, 28, 28), generator=torch.Generator().manual_seed(0)) * 2.0 - 1.0
    labels = torch.arange(6)

    def former_pixel(is_flow: bool):
        def loss(net, x, y, generator):  # noqa: ANN001
            dropped = drop_labels(y, p_uncond, null_index, generator)
            if is_flow:
                return flow_loss(net, x, dropped, generator)
            return ddpm_loss(net, x, dropped, schedule, generator)

        return loss

    wrapper = LatentWrapper(Autoencoder(profile.ae), 1.5)
    cases = {
        "ddpm_unet_pixel": former_pixel(False),
        "fm_unet_pixel": former_pixel(True),
        "ddpm_unet_latent": latent_loss_fn(wrapper, schedule, ddpm_loss, p_uncond, null_index),
        "cvae_bern_pixel": negative_elbo_loss_fn(profile.vae),
    }
    for name, former in cases.items():
        cfg = registry.config_for(name, profile)
        torch.manual_seed(1)
        net = registry.build_network(name, cfg)
        values = []
        for loss_fn in (registry.training_loss_fn(name, cfg, schedule=schedule, wrapper=wrapper), former):
            torch.manual_seed(2)
            values.append(loss_fn(net, images, labels, torch.Generator().manual_seed(3)))
        assert torch.equal(values[0], values[1]), name


def test_training_loss_refuses_what_has_no_single_loss() -> None:
    profile = smoke_profile()
    with pytest.raises(ValueError, match="training_gan"):
        registry.training_loss_fn("cgan_sn_pixel", profile)
    with pytest.raises(ValueError, match="schedule"):
        registry.training_loss_fn("ddpm_unet_pixel", profile)
    with pytest.raises(ValueError, match="wrapper"):
        registry.training_loss_fn("ddpm_unet_latent", profile)


def test_spec_samplers_agree_with_the_axis_table() -> None:
    """spec 允許的取樣器集合就是 §4.8 axis 表裡那個模型的取樣器集合，一個不多一個不少。"""
    for name in MODELS:
        spec = registry.spec(name)
        from_table = {sampler for (model, sampler) in AXIS_BY_MODEL_SAMPLER if model == name}
        assert set(spec.samplers) == from_table, name
        assert set(spec.samplers) <= set(SAMPLERS)


def test_protocol_and_visual_samplers_are_allowed_samplers() -> None:
    for name in MODELS:
        spec = registry.spec(name)
        sampler, steps = spec.protocol
        assert sampler in spec.samplers
        assert spec.vis_sampler in spec.samplers or spec.vis_sampler in ("ddim", "euler")
        if sampler in ONE_SHOT_SAMPLERS:
            assert steps == 1
        else:
            assert steps > 1


def test_protocol_cells_keep_the_phase6_entries() -> None:
    """V1／V3／V11 挑格位用的表：Phase 6 的四個條目不能變，Phase 8 的四個是一次前向。"""
    cells = registry.protocol_cells()
    assert cells["ddpm_unet_pixel"] == ("ancestral", 1000)
    assert cells["fm_unet_pixel"] == ("euler", 50)
    assert cells["ddpm_unet_latent"] == ("ancestral", 1000)
    assert cells["ddpm_dit_pixel"] == ("ancestral", 1000)
    assert cells["cvae_bern_pixel"] == ("prior", 1)
    assert cells["cgan_sn_pixel"] == ("direct", 1)
    assert cells["cgan_mlp2014_pixel"] == ("direct", 1)
    assert cells["ae_prior_latent"] == ("gmm", 1)
    assert set(cells) == set(MODELS)


def test_flow_models_are_the_velocity_models() -> None:
    assert registry.flow_models() == ("fm_unet_pixel",)
    assert registry.spec("fm_unet_pixel").objective == "velocity"
    assert all(registry.spec(m).objective == "eps" for m in DIFFUSION_MODELS if m != "fm_unet_pixel")
    assert all(registry.spec(m).objective is None for m in MODELS if m not in DIFFUSION_MODELS)


def test_only_the_ae_prior_prior_cell_is_unconditional() -> None:
    """§4.7：N(0, I) 不知道類別；其他每一個 (模型, 取樣器) 都是條件生成。"""
    for name in MODELS:
        spec = registry.spec(name)
        for sampler in spec.samplers:
            expected = not (name == "ae_prior_latent" and sampler == "prior")
            assert spec.is_conditional(sampler) is expected, (name, sampler)


# --------------------------------------------------------------------------------------
# 建構：與 Phase 6 的腳本建的是同一個網路
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("smoke", [False, True])
def test_diffusion_networks_match_direct_construction(smoke: bool) -> None:
    """登錄表建的網路要能載入 Phase 6 的 checkpoint：state_dict 的鍵與形狀逐一相同。"""
    profile = smoke_profile() if smoke else default_profile()
    z = profile.ae.z_channels
    direct = {
        "ddpm_unet_pixel": UNet(profile.unet),
        "fm_unet_pixel": UNet(profile.unet),
        "ddpm_unet_latent": UNet(replace(profile.unet, in_channels=z, out_channels=z)),
        "ddpm_dit_pixel": DiT(profile.dit),
    }
    for name in DIFFUSION_MODELS:
        built = registry.build_network(name, profile).state_dict()
        expected = direct[name].state_dict()
        assert list(built) == list(expected), name
        assert all(built[k].shape == expected[k].shape for k in built), name


def test_ae_prior_has_no_network_of_its_own() -> None:
    with pytest.raises(ValueError, match="C-link"):
        registry.build_network("ae_prior_latent", default_profile())


# --------------------------------------------------------------------------------------
# checkpoint 與訓練摘要的路徑
# --------------------------------------------------------------------------------------


def test_checkpoint_paths() -> None:
    assert registry.checkpoint_path("ddpm_unet_pixel", 1, False).name == "ddpm_unet_pixel_s1.pt"
    assert registry.checkpoint_path("ddpm_unet_pixel", 1, True).name == "smoke_ddpm_unet_pixel_s1.pt"
    # §4.8：C-link 的三個種子共用同一個自編碼器
    for seed in (0, 1, 2):
        assert registry.checkpoint_path("ae_prior_latent", seed, False).name == "ae_s0.pt"
    assert registry.checkpoint_path("ae_prior_latent", 2, True).name == "smoke_ae_s0.pt"
    assert registry.autoencoder_path(False).name == "ae_s0.pt"
    # 有訓練的變體有自己的檔名；不訓練的變體（gmm30）借用基底的 checkpoint
    assert registry.checkpoint_path("cvae_bern_pixel_dz2", 0, False).name == "cvae_bern_pixel_dz2_s0.pt"
    assert registry.checkpoint_path("cvae_bern_pixel_gmm30", 1, False).name == "cvae_bern_pixel_s1.pt"
    assert registry.checkpoint_path("cgan_sn_pixel_noema", 2, False).name == "cgan_sn_pixel_noema_s2.pt"


def test_train_summary_paths() -> None:
    assert registry.train_summary_path("ddpm_dit_pixel", 1) == TRAIN_RESULTS_DIR / "ddpm_dit_pixel_s1.json"
    assert registry.train_summary_path("cvae_bern_pixel", 0) == TRAIN_RESULTS_DIR / "cvae_bern_pixel_s0.json"
    assert registry.train_summary_path("cvae_bern_pixel_dz2", 0) == ABLATION_TRAIN_DIR / "cvae_bern_pixel_dz2_s0.json"
    assert registry.train_summary_path("cvae_bern_pixel_gmm30", 0) == TRAIN_RESULTS_DIR / "cvae_bern_pixel_s0.json"
    assert registry.train_summary_path("ae_prior_latent", 0) is None


def test_load_trained_names_the_missing_checkpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(registry, "CHECKPOINT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="ddpm_dit_pixel"):
        registry.load_trained("ddpm_dit_pixel", 2, smoke_profile(), "cpu", smoke=True)


# --------------------------------------------------------------------------------------
# 變體：只換宣告的那一個區塊
# --------------------------------------------------------------------------------------


def test_config_for_returns_the_profile_unchanged_for_base_models() -> None:
    profile = default_profile()
    for name in MODELS:
        assert registry.config_for(name, profile) is profile


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_config_for_changes_only_the_declared_block(name: str) -> None:
    """變體的 profile 與基底只差它宣告覆寫的那幾個欄位，其他區塊逐一相同。

    cell JSON 的 `metadata.config` 就是這份 profile，所以它必須自我描述：
    看 JSON 就知道這一格跑的是哪個設定，不必回頭查變體表。
    """
    profile = default_profile()
    variant = VARIANTS[name]
    patched = registry.config_for(name, profile)
    assert patched is not profile
    for field in profile.__dataclass_fields__:
        if field == variant.profile_field:
            block, base_block = getattr(patched, field), getattr(profile, field)
            for key, value in variant.overrides:
                assert getattr(block, key) == value, (name, key)
            untouched = [k for k in base_block.__dataclass_fields__ if k not in dict(variant.overrides)]
            assert all(getattr(block, k) == getattr(base_block, k) for k in untouched), name
        else:
            assert getattr(patched, field) == getattr(profile, field), (name, field)
    # 變體的 spec 沿用基底的一切
    assert registry.spec(name).family == registry.spec(base_model(name)).family
    assert registry.spec(name).samplers == registry.spec(base_model(name)).samplers


# --------------------------------------------------------------------------------------
# C-link 的一次前向路徑（未訓練的自編碼器，CPU）
# --------------------------------------------------------------------------------------


def _ae_loaded(profile) -> registry.LoadedModel:
    torch.manual_seed(0)
    wrapper = LatentWrapper(Autoencoder(profile.ae), scale_factor=1.0)
    return registry.LoadedModel(registry.spec("ae_prior_latent"), profile, None, wrapper)


def test_ae_prior_shape_transform_and_efficiency() -> None:
    profile = smoke_profile()
    loaded = _ae_loaded(profile)
    assert registry.sample_shape(loaded) == loaded.wrapper.latent_shape
    # C-link 的取樣器自己解碼（見 `_decode`），像素轉換是恆等
    assert registry.pixel_transform(loaded) is None
    assert registry.sampling_params(loaded) == parameter_count(loaded.wrapper.autoencoder.decoder)
    assert registry.probe_gflops(loaded, "cpu") > 0


@pytest.mark.parametrize("sampler", ["prior", "gauss", "gmm"])
def test_ae_prior_samplers_produce_images(sampler: str, fake_train) -> None:
    """三個 C-link 取樣器都回像素形狀的張量；gauss／gmm 帶擬合紀錄與種子。"""
    from conftest import _make_split

    profile = smoke_profile()
    loaded = _ae_loaded(profile)
    cell = Cell.of("ae_prior_latent", sampler, 1, "tau", 1.0, 0)
    # 全共變異高斯要每類多於 d = 4·7·7 = 196 個點才估得出來（真實訓練集每類 6,000 點）；
    # 對角 GMM 沒有這個要求，用共用的小 fixture 就夠。
    source = _make_split(n_per_class=256, seed=0) if sampler == "gauss" else fake_train
    split = Split(images=source.images, labels=source.labels)
    build = registry.build_sampler(cell, loaded, None, device="cpu", fit_split=split)
    shape = (20, *registry.sample_shape(loaded))
    out = build.sampler(
        shape=shape, labels=torch.arange(10).repeat_interleave(2), w=cell.value,
        generator=torch.Generator().manual_seed(0), device="cpu",
    )
    assert out.shape == (20, 1, 28, 28)
    assert torch.isfinite(out).all()
    if sampler == "prior":
        assert build.fit is None
    else:
        assert build.fit["kind"] == sampler
        assert build.fit["seed_key"] == "fit|ae_prior_latent|s0"
        assert build.fit["points"] == len(source)
        if sampler == "gmm":
            assert build.fit["components"] == profile.gmm.components
            assert len(build.fit["final_log_likelihood_per_class"]) == 10


def test_density_samplers_require_the_fit_split() -> None:
    loaded = _ae_loaded(smoke_profile())
    with pytest.raises(ValueError, match="fit_split"):
        registry.build_sampler(Cell.of("ae_prior_latent", "gauss", 1, "tau", 1.0, 0), loaded, None, device="cpu")


def test_build_sampler_rejects_a_sampler_the_model_does_not_have() -> None:
    loaded = _ae_loaded(smoke_profile())
    with pytest.raises(ValueError, match="沒有取樣器"):
        registry.build_sampler(Cell("ae_prior_latent", "ddim", 50, 2.0, 0), loaded, None, device="cpu")
