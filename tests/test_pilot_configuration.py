# Phase 11 的先導設定（plan.md §4.5、§4.7 第 7 項、§4.8、§6、Phase 11 任務 4）。
"""先導的設定要釘住四件事。

1. 先導矩陣是 §6 那 20 格加上 Phase 12 補的 DiT 4× 探針兩格（共 22 格），而且只在標記為 CIFAR-10 的目錄裡出現；倉庫根目錄的 153／72 格與 30 個配方一個不多。
2. CIFAR-10 的 profile 與協定只差 plan.md 寫明的幾件事：48 個 epoch 仍是 18,720 步、閘門只記錄、`mem_hist_max` 依規則訂定（已訂為 16.0）。
3. 預算探針的「接續續訓」確實等於同一個網路訓練得更久：從 origin 的 `_last.pt` 接著跑 1 個 epoch，與一次跑完
   2 個 epoch 逐位元相同（CPU）。這是 §4.5 那句「接續續訓就是更長的訓練」的證據，少了它，2 倍與 4 倍預算的格位
   量到的可能是另一條軌跡。
4. `mem_hist_max` 還沒訂的時候，`evaluate.py` 不評估任何格位；`reference.py --sanity` 記下規則要的分位數。
"""

from __future__ import annotations

import json

import pytest
import torch

from conftest import load_script
from genlab import registry
from genlab import training as training_module
from genlab.config import (
    CIFAR10_EPOCHS,
    CIFAR10_MEM_HIST_MAX,
    DATASET_ENV,
    DATASET_MARKER,
    cifar10_profile,
    replace,
    smoke_profile,
)
from genlab.data import Split, steps_per_epoch
from genlab.diffusion.schedule import NoiseSchedule
from genlab.eval.memorization import calibrate
from genlab.matrix import (
    PILOT_VARIANTS,
    VARIANTS,
    build_ablation_matrix,
    build_matrix,
    known_models,
    parse_cell_id,
)
from genlab.utils import TRAIN_RESULTS_DIR


@pytest.fixture()
def cifar10_dir(tmp_path, monkeypatch):
    (tmp_path / DATASET_MARKER).write_text(json.dumps({"dataset": "cifar10"}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    return tmp_path


PILOT_IDS = [
    "ddpm_unet_pixel-ddim50-w1.0-s0", "ddpm_unet_pixel-ddim50-w2.0-s0",
    "fm_unet_pixel-euler50-w1.0-s0", "fm_unet_pixel-euler50-w2.0-s0",
    "ddpm_unet_latent-ddim50-w1.0-s0", "ddpm_unet_latent-ddim50-w2.0-s0",
    "ddpm_dit_pixel-ddim50-w1.0-s0", "ddpm_dit_pixel-ddim50-w2.0-s0",
    "cvae_bern_pixel_sigma-prior1-tau1.0-s0", "cvae_bern_pixel_sigma-gmm1-tau1.0-s0",
    "cgan_sn_pixel-direct1-psiinf-s0",
    "ae_prior_latent-prior1-tau1.0-s0", "ae_prior_latent-gauss1-tau1.0-s0", "ae_prior_latent-gmm1-tau1.0-s0",
    "ddpm_unet_pixel_b2-ddim50-w1.0-s0", "ddpm_unet_pixel_b2-ddim50-w2.0-s0",
    "ddpm_unet_pixel_b4-ddim50-w1.0-s0", "ddpm_unet_pixel_b4-ddim50-w2.0-s0",
    "ddpm_dit_pixel_b2-ddim50-w1.0-s0", "ddpm_dit_pixel_b2-ddim50-w2.0-s0",
]

# Phase 12 任務 3(c) 在先導目錄多了一個預算探針（DiT 的 4 倍），接在原本 20 格之後；前 20 個 id 與順序不動，
# 先導表的 20 列因此也不動（plan.md §6 的 Phase 12 段）。
PHASE12_PROBE_IDS = ["ddpm_dit_pixel_b4-ddim50-w1.0-s0", "ddpm_dit_pixel_b4-ddim50-w2.0-s0"]


def test_pilot_matrix_is_the_twenty_cells_of_section_6(cifar10_dir) -> None:
    cells = build_matrix()
    assert [c.cell_id for c in cells] == PILOT_IDS + PHASE12_PROBE_IDS
    assert [c.cell_id for c in cells][:20] == PILOT_IDS
    assert all(parse_cell_id(c.cell_id) == c for c in cells)
    assert build_ablation_matrix() == []
    axes = {c.cell_id: c.axis for c in cells}
    assert axes["ddpm_unet_pixel-ddim50-w2.0-s0"] == "A"
    assert axes["fm_unet_pixel-euler50-w2.0-s0"] == "B"
    assert axes["ddpm_unet_latent-ddim50-w2.0-s0"] == "C"
    assert axes["ddpm_dit_pixel-ddim50-w2.0-s0"] == "D"
    assert axes["cvae_bern_pixel_sigma-prior1-tau1.0-s0"] == "E"
    assert axes["cgan_sn_pixel-direct1-psiinf-s0"] == "F"
    assert axes["ddpm_unet_pixel_b4-ddim50-w1.0-s0"] == "A" and axes["ddpm_dit_pixel_b2-ddim50-w1.0-s0"] == "D"


def test_mnist_listings_are_unchanged_at_the_repository_root(tmp_path, monkeypatch) -> None:
    """預算探針放在自己的表裡：MNIST 的主矩陣、消融矩陣、變體清單與配方清單一個都不多。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATASET_ENV, raising=False)
    assert len(build_matrix()) == 153 and len(build_ablation_matrix()) == 72
    assert len(registry.trained_recipes()) == 30
    assert not set(PILOT_VARIANTS) & set(VARIANTS)
    assert set(PILOT_VARIANTS) <= set(known_models())


def test_budget_probe_variants_resolve_through_the_registry() -> None:
    profile = cifar10_profile()
    for name, epochs, origin in (
        ("ddpm_unet_pixel_b2", 96, "ddpm_unet_pixel"),
        ("ddpm_unet_pixel_b4", 192, "ddpm_unet_pixel_b2"),
        ("ddpm_dit_pixel_b2", 96, "ddpm_dit_pixel"),
    ):
        assert PILOT_VARIANTS[name].resume_from == origin
        assert registry.config_for(name, profile).train.epochs == epochs
        assert registry.spec(name).checkpoint_stem == name
        assert registry.checkpoint_path(name, 0, False).name == f"{name}_s0.pt"
        assert registry.train_summary_path(name, 0) == TRAIN_RESULTS_DIR / f"{name}_s0.json"
    assert "ddim" in registry.spec("ddpm_unet_latent").samplers and "ddim" in registry.spec("ddpm_dit_pixel").samplers


def test_budget_probe_variants_build_the_network_of_their_base() -> None:
    """`ddpm_dit_pixel_b2` 是 DiT（CHANGELOG 2026-09-17-05）：`build_network` 曾經比對名字本身，把它建成 U-Net，
    讀 DiT 的 `_last.pt` 時才失敗；評估與取樣也走同一個函式，所以每個探針建出的網路都必須與基底同一種。"""
    profile = smoke_profile()
    for name, variant in PILOT_VARIANTS.items():
        built = registry.build_network(name, registry.config_for(name, profile))
        base = registry.build_network(variant.base, profile)
        assert type(built) is type(base), name
        assert sum(p.numel() for p in built.parameters()) == sum(p.numel() for p in base.parameters()), name


def test_cifar10_profile_keeps_the_budget_in_steps() -> None:
    """48 個 epoch 在 50,000 張上仍是 18,720 步；GAN 的 18,720 次更新分成 48 個 epoch、每個 390 次。"""
    profile = cifar10_profile()
    per_epoch = steps_per_epoch(profile.data.train_size, profile.train.batch_size, profile.train.drop_last)
    assert per_epoch * profile.train.epochs == 18_720 and profile.train.epochs == CIFAR10_EPOCHS
    assert steps_per_epoch(profile.data.train_size, profile.vae_train.batch_size) * profile.vae_train.epochs == 18_720
    assert profile.gan.budget_updates == 18_720 and profile.gan.budget_updates // profile.gan.epochs == per_epoch
    assert profile.judge.enforce_min_accuracy is False
    assert profile.ae_train.enforce_gate is False
    assert profile.evaluation.mem_hist_max == CIFAR10_MEM_HIST_MAX
    # 協定其餘的值照舊
    assert profile.train.lr == 2e-4 and profile.train.ema_decay == 0.999 and profile.train.p_uncond == 0.1
    assert profile.evaluation.images_per_class == 1000 and profile.evaluation.prdc_k == 5
    assert profile.pilot.tstr_range_pp == 2.0 and profile.pilot.tstr_range_ceiling_std_multiple == 5.0


def _train(model_name: str, epochs: int, split: Split, *, resume: bool = False) -> dict:
    profile = smoke_profile()
    config = replace(profile.train, epochs=epochs)
    schedule = NoiseSchedule(profile.schedule, device="cpu")
    loss_fn = registry.training_loss_fn("ddpm_unet_pixel", profile, schedule=schedule)
    return training_module.train(
        model_factory=lambda: registry.build_network("ddpm_unet_pixel", profile),
        model_name=model_name,
        train_seed=0,
        split=split,
        loss_fn=loss_fn,
        config=config,
        device="cpu",
        resume=resume,
    )


def test_continuation_equals_one_longer_run(tmp_path, monkeypatch, fake_train) -> None:
    split = Split(images=fake_train.images, labels=fake_train.labels)

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "continued")
    _train("m", 1, split)
    provenance = training_module.prepare_continuation("m_b2", "m", 0)
    assert provenance["model"] == "m" and provenance["epoch"] == 1 and provenance["step"] == 2
    continued = _train("m_b2", 2, split, resume=True)
    assert training_module.prepare_continuation("m_b2", "m", 0) is None  # 自己已有續跑點：一般的續跑

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path / "straight")
    straight = _train("m", 2, split)

    assert continued["steps"] == straight["steps"] == 4
    a = torch.load(continued["checkpoint"], map_location="cpu", weights_only=False)
    b = torch.load(straight["checkpoint"], map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        for name, tensor in a[key].items():
            assert torch.equal(tensor, b[key][name]), (key, name)
    assert continued["loss_curve"] == straight["loss_curve"]


def test_resume_reads_the_checkpoint_on_the_cpu(tmp_path, monkeypatch, fake_train) -> None:
    """GPU 上的續跑（CHANGELOG 2026-09-17-04）：`torch.load(map_location=cuda)` 會把資料 generator 的 ByteTensor 狀態搬到 GPU，
    `Generator.set_state` 只收 CPU 的，於是 `ddpm_unet_pixel_b2` 一開始接續就失敗。CPU 上跑的測試碰不到那個裝置，
    所以這裡釘住讀檔的位置：兩個訓練迴圈續跑時都把 `_last.pt` 讀到 CPU，狀態再由各自的 `load_state_dict` 搬到參數的裝置。"""
    import genlab.training_gan as training_gan_module

    real_load = torch.load
    seen: list[object] = []

    def recording_load(path, *args, **kwargs):  # noqa: ANN001, ANN202
        if str(path).endswith("_last.pt"):
            seen.append(kwargs.get("map_location"))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", recording_load)
    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    split = Split(images=fake_train.images, labels=fake_train.labels)
    _train("m", 1, split)
    _train("m", 2, split, resume=True)
    gan = smoke_profile().gan
    for epochs in (1, 2):
        training_gan_module.train_gan(
            config=replace(gan, epochs=epochs, budget_updates=2 * epochs), model_name="g", train_seed=0,
            split=split, device="cpu", resume=epochs == 2,
        )
    assert seen == ["cpu", "cpu"]


def test_an_interrupted_continuation_still_knows_its_origin(tmp_path, monkeypatch, fake_train) -> None:
    """第一次接續就被中斷時，自己已經有 `_last.pt`、也還沒有摘要：出處從 origin 重建，`train.py` 的摘要才不會少了 `resumed_from`。"""
    import inspect

    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    _train("m", 1, Split(images=fake_train.images, labels=fake_train.labels))
    first = training_module.prepare_continuation("m_b2", "m", 0)
    assert training_module.prepare_continuation("m_b2", "m", 0) is None  # 不再複製
    assert training_module.continuation_provenance("m", 0) == first
    assert "continuation_provenance(origin_run" in inspect.getsource(load_script("train"))


def test_continuation_requires_a_finished_origin(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(training_module, "CHECKPOINT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="origin|m_origin"):
        training_module.prepare_continuation("m_b2", "m_origin", 0)


def test_calibration_records_the_distance_quantiles() -> None:
    generator = torch.Generator().manual_seed(0)
    train = torch.rand(40, 1, 28, 28, generator=generator) * 2 - 1
    test = torch.rand(20, 1, 28, 28, generator=generator) * 2 - 1
    out = calibrate(test, train, percentile=1.0, split_fraction=0.5, seed=1, bins=8, hist_max=None,
                    distance_quantiles=(0.5, 0.999))
    assert out["null_hist"] is None
    quantiles = out["distance_quantiles"]
    assert set(quantiles) == {"0.5", "0.999", "max", "n"} and quantiles["n"] == 20
    assert quantiles["0.5"] <= quantiles["0.999"] <= quantiles["max"]
    with_bins = calibrate(test, train, percentile=1.0, split_fraction=0.5, seed=1, bins=8, hist_max=16.0)
    assert sum(with_bins["null_hist"]) == with_bins["measurement_count"]


def test_evaluate_refuses_before_mem_hist_max_is_set(cifar10_dir, monkeypatch) -> None:
    import genlab.config as config_module

    monkeypatch.setattr(config_module, "CIFAR10_MEM_HIST_MAX", None)
    evaluate = load_script("evaluate")
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--cell", "ddpm_unet_pixel-ddim50-w2.0-s0"])
    with pytest.raises(SystemExit, match="mem_hist_max"):
        evaluate.main()


def test_autoencoder_gate_without_references_reports_nothing(cifar10_dir) -> None:
    train_ae = load_script("train_ae")
    code, stats = train_ae.run_gate(None, cifar10_profile(), "cpu", 0)
    assert code == 1 and stats is None
