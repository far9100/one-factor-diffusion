# Phase 9 的穩健性特徵空間（plan.md §4.7 第 6 項）。
"""四件事：像素 PCA 的成分正交、能重建低秩資料、正負號有固定慣例；編碼器空間回傳攤平的後驗均值；
每個空間的特徵與批次大小無關；協定 judge 經 `feature_block` 算出的數字與 `evaluate.py` 走的
`report.feature_metrics` 逐位元相同——最後這條是重打分正確性的單元版本，GPU 上的版本是 `rescore.py --check`。
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
import torch

from genlab.config import AEConfig, ClassifierConfig, default_profile, smoke_profile
from genlab.data import Split
from genlab.eval import feature_spaces as fs
from genlab.eval.feature_metrics import feature_stats
from genlab.eval.report import feature_metrics
from genlab.nn.autoencoder import Autoencoder
from genlab.nn.classifier import Classifier


def test_space_table_names_the_protocol_judge_and_four_robustness_spaces() -> None:
    assert fs.ROBUST_SPACES[0] == fs.PROTOCOL_SPACE == "judge"
    assert set(fs.ROBUST_SPACES) == set(fs.SPACE_SPECS)
    kinds = [fs.space_spec(name).kind for name in fs.ROBUST_SPACES]
    assert kinds == ["classifier", "classifier", "classifier", "encoder", "pca"]
    with pytest.raises(ValueError):
        fs.space_spec("inception")


def test_each_robust_judge_changes_one_thing() -> None:
    profile = default_profile()
    assert fs.judge_seed("judge", profile) == fs.judge_seed("judge_f64", profile) == profile.judge.seed == 12345
    assert fs.judge_seed("judge_s1", profile) not in (profile.judge.seed, 1)
    assert fs.classifier_config("judge_s1", profile) == profile.classifier
    changed = fs.classifier_config("judge_f64", profile)
    assert changed.feature_dim == 64
    assert replace(changed, feature_dim=profile.classifier.feature_dim) == profile.classifier
    with pytest.raises(ValueError):
        fs.judge_seed("pixel_pca", profile)


def test_pixel_pca_components_are_orthonormal_and_reconstruct_low_rank_data() -> None:
    generator = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(784, 5, generator=generator, dtype=torch.float64))[0]
    scales = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
    codes = torch.randn(400, 5, generator=generator, dtype=torch.float64) * scales
    offset = 0.1 * torch.randn(784, generator=generator, dtype=torch.float64)
    images = (codes @ basis.T + offset).reshape(400, 1, 28, 28)

    fitted = fs.fit_pixel_pca(images, n_components=5)
    components = fitted["components"]
    assert torch.allclose(components @ components.T, torch.eye(5, dtype=torch.float64), atol=1e-10)
    space = fs.PixelPCASpace(fitted["mean"], components)
    projected = space.embed(images)
    assert torch.allclose(projected @ components + fitted["mean"], images.flatten(1), atol=1e-8)
    assert fitted["explained_variance_ratio"] == pytest.approx(1.0, abs=1e-9)
    # 正負號慣例：每個成分絕對值最大的分量是正的；成分依變異由大到小
    peaks = components.gather(1, components.abs().argmax(dim=1, keepdim=True))
    assert bool((peaks > 0).all())
    variances = projected.var(dim=0)
    assert bool((variances[:-1] >= variances[1:]).all())
    with pytest.raises(ValueError):
        fs.fit_pixel_pca(images, n_components=785)


def test_encoder_space_returns_flat_posterior_means() -> None:
    torch.manual_seed(0)
    autoencoder = Autoencoder(AEConfig(channels=(8, 16, 32))).eval()
    space = fs.EncoderSpace(autoencoder).eval()
    images = torch.rand(6, 1, 28, 28) * 2 - 1
    with torch.no_grad():
        features = space.embed(images)
        mu, _ = autoencoder.encode(images)
    assert features.shape == (6, autoencoder.config.z_channels * 7 * 7)
    assert torch.equal(features, mu.flatten(1))
    assert all(not parameter.requires_grad for parameter in space.parameters())


@pytest.mark.parametrize("kind", ["classifier", "encoder", "pca"])
def test_space_features_do_not_depend_on_the_batch_size(kind, fake_test) -> None:
    torch.manual_seed(0)
    if kind == "classifier":
        space = Classifier(ClassifierConfig()).eval()
    elif kind == "encoder":
        space = fs.EncoderSpace(Autoencoder(AEConfig(channels=(8, 16, 32)))).eval()
    else:
        fitted = fs.fit_pixel_pca(fake_test.images, n_components=16)
        space = fs.PixelPCASpace(fitted["mean"], fitted["components"]).eval()
    small = fs.space_features(space, fake_test.images, batch_size=7)
    large = fs.space_features(space, fake_test.images, batch_size=512)
    assert small.shape == large.shape
    assert torch.allclose(small.to(torch.float64), large.to(torch.float64), atol=1e-5)


def test_feature_block_equals_report_feature_metrics_for_the_judge(fake_train, fake_test) -> None:
    """重打分的單元版本：同一個 judge、同一組影像，兩條路徑的 FD 與逐類 PRDC 完全相同。"""
    torch.manual_seed(0)
    profile = smoke_profile()
    judge = Classifier(profile.classifier).eval()
    generated = Split(images=fake_train.images, labels=fake_train.labels)
    real_test = Split(images=fake_test.images, labels=fake_test.labels)
    with torch.no_grad():
        expected = feature_metrics(judge, generated, real_test, profile)
        real_features = fs.space_features(judge, real_test.images)
        stats = feature_stats(real_features, ridge=profile.evaluation.fd_ridge)
        got = fs.feature_block(
            fs.space_features(judge, generated.images), generated.labels, real_features, real_test.labels, stats,
            ridge=profile.evaluation.fd_ridge, k=profile.evaluation.prdc_k, labels_source="conditioning",
        )
    assert got["fd"] == expected["fd"]
    assert got["prdc"] == expected["prdc"]


def test_agreement_flags_a_rescore_that_drifts_from_the_cell_json() -> None:
    prdc = {"precision": 0.9, "recall": 0.8, "density": 1.0, "coverage": 0.85}
    cell = {"features": {"fd": 10.0, "prdc": prdc}, "trts": {"accuracy": 0.98}}
    close = {"features": {"fd": 10.0 + 5e-4, "prdc": dict(prdc)}, "trts": {"accuracy": 0.98}}
    assert fs.agreement(close, cell)["passed"]
    assert not fs.agreement({**close, "features": {"fd": 10.01, "prdc": dict(prdc)}}, cell)["passed"]
    assert not fs.agreement({**close, "features": {"fd": 10.0, "prdc": {**prdc, "density": 1.002}}}, cell)["passed"]
    assert not fs.agreement({**close, "trts": None}, cell)["passed"]  # 一邊有 TRTS 一邊沒有
    assert fs.agreement({**close, "trts": None}, {**cell, "trts": None})["passed"]


def test_file_sha256_matches_hashlib(tmp_path) -> None:
    path = tmp_path / "space.pt"
    path.write_bytes(b"genlab" * 100_000)
    assert fs.file_sha256(path) == hashlib.sha256(b"genlab" * 100_000).hexdigest()


def test_load_space_names_the_script_that_makes_a_missing_checkpoint(tmp_path) -> None:
    profile = default_profile()
    with pytest.raises(FileNotFoundError, match="train_ae.py --train-seed 1"):
        fs.load_space("ae_s1", profile, "cpu", checkpoint_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="--robust-spaces"):
        fs.load_space("judge_f64", profile, "cpu", checkpoint_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="--judge"):
        fs.load_space("judge", profile, "cpu", checkpoint_dir=tmp_path)


def test_load_space_round_trips_a_saved_pca_and_a_64_dimensional_judge(tmp_path, fake_test) -> None:
    profile = smoke_profile()
    fitted = fs.fit_pixel_pca(fake_test.images, n_components=8)
    torch.save(fitted, tmp_path / "pixel_pca.pt")
    space = fs.load_space("pixel_pca", profile, "cpu", checkpoint_dir=tmp_path)
    reference = fs.PixelPCASpace(fitted["mean"], fitted["components"])
    assert torch.equal(space.embed(fake_test.images[:4]), reference.embed(fake_test.images[:4]))

    torch.manual_seed(0)
    config = fs.classifier_config("judge_f64", profile)
    judge = Classifier(config)
    torch.save({"model": judge.state_dict(), "config": config, "seed": 12345}, tmp_path / "judge_f64.pt")
    loaded = fs.load_space("judge_f64", profile, "cpu", checkpoint_dir=tmp_path)
    assert not loaded.training
    assert fs.space_features(loaded, fake_test.images[:4]).shape == (4, 64)
