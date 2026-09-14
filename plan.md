# Implementation Plan: Foundational Generative Models on MNIST

Baseline DDPM plus four single-variable axes (DDIM sampler, Flow-Matching objective, latent-space diffusion, DiT backbone), evaluated by one shared pipeline. Derived from the study-group proposal「生成模型實作」. This document is normative for the coding agent.

## 0. How to use this document

1. Work through the phases of §5 in order (Phase 0 → Phase 8), tasks in the order listed. A phase is finished when every item of its Acceptance list holds and the work is committed with its CHANGELOG line. Then stop and ask the author whether to start the next phase (§2.4); nothing of the next phase is written before the author says yes. Phase 0 flows straight into Phase 1, so the first stop comes after the baseline DDPM. There is no calendar in this plan; the only waiting is for the author's answer.
2. §2 and §4 are normative for every phase; §6 fixes the experiment matrix; §7 maps the papers to the code; §8 lists what is not built; §9 is the final checklist.
3. Values marked "protocol constant" (collected in §4.9) are changed only by the author. If one looks wrong, say so with numbers and wait.
4. Where the plan is silent, choose the simplest option that keeps the single-variable design intact and state the choice in the task's CHANGELOG line.
5. Build nothing that is not listed here (§8). Produce no file, figure, script or document that no task asks for.

## 1. Project summary

### 1.1 Purpose

Modern image generators combine latent-space diffusion, a Transformer backbone and a Flow-Matching training objective, and all of them rest on DDPM-style training and sampling with classifier-free guidance. The community reads the foundational papers, implements each method, and compares the trade-offs of each technique with one evaluation pipeline. The implementation isolates the individual contribution of each technique: starting from a DDPM baseline, each axis replaces exactly one variable. Phase 8 adds the two historical baselines the proposal listed as reading only, a class-conditional VAE and a conditional GAN, evaluated by the same pipeline, so that the VAE → GAN → diffusion lineage has numbers on one table. They are different families, not single-variable changes, and the tables say so.

### 1.2 What is built

| Item | What changes relative to the baseline | Compared against |
|---|---|---|
| Baseline DDPM | Nothing. Pixel space, U-Net predicts ε, linear β schedule, ancestral sampling, T = 1000 | — |
| Axis A, sampler: DDIM | Sampler only. Deterministic sampler derived from the non-Markovian forward process, run on the baseline weights with fewer steps | Baseline (ancestral) on the same weights |
| Axis B, objective: Flow Matching | Training objective only. The same U-Net regresses the velocity of a linear interpolation path; sampling is an Euler ODE solve | Axis A (DDIM) at the same number of steps. Both are deterministic, but the objective, the probability path it induces and the first-order integrator change together; the gap is not attributable to the objective alone, and the step figure's caption says so |
| Axis C, space: LDM | Operating space only. A small KL-regularised autoencoder compresses images to a latent, and DDPM runs on that latent (no perceptual or adversarial loss) | Baseline (same U-Net configuration, same sampler) |
| Axis D, backbone: DiT | Backbone only. Patchified Transformer with adaLN-Zero conditioning replaces the U-Net; pixel space. Matched on parameter count, not on FLOPs: at d = 256 the DiT costs about 1.3x the U-Net per forward, so the efficiency table reports both | Baseline (same objective, same sampler) |
| Setting E, family: VAE (Phase 8) | A different family, not a single-variable change. Class-conditional convolutional VAE with a Bernoulli decoder on dynamically binarised data (Kingma & Welling 2014; Kingma et al. 2014 M2 conditioning; Burda et al. 2016 for the binarisation), d_z = 20, one decoder call per image; the continuous-Bernoulli likelihood (Loaiza-Ganem & Cunningham 2019) is an ablation variant, because on data with atoms its density is unbounded (§4.4). Its sharpening knob is the prior temperature τ; a second sampler decodes a per-class GMM fitted on the posterior means (Ghosh et al. 2020). Typical scale of its family, not parameter-matched | Every configuration under the same protocol, at each family's unsharpened point and along its knob |
| Setting F, family: GAN (Phase 8) | A different family. DCGAN-scale conditional GAN with spectral normalisation, hinge loss, projection discriminator, conditional BatchNorm in the generator and generator EMA (Radford et al. 2016; Miyato et al. 2018; Miyato & Koyama 2018; Yazıcı et al. 2019), one generator call per image. Its knob is the truncation threshold ψ (Brock et al. 2019). Typical scale of its family | As E |

Diagnostics of Phase 8, kept out of the main table: F0, the 2014 MLP conditional GAN of Goodfellow et al. and Mirza & Osindero with its original loss and SGD recipe, at ψ = ∞ only, three seeds, no gate (collapse or divergence is itself the result); C-link, the axis-C autoencoder `ae_s0` used as a generator with three priors, N(0, I), a per-class Gaussian and a per-class GMM, which isolates the prior as the one variable between a VAE-like two-stage model and axis C's diffusion prior.

Shared by the four diffusion models: MNIST loading, class conditioning with classifier-free guidance (random label dropping at training, guided combination at sampling), the training loop, and the evaluation interface. E and F share the data loading, the evaluation interface and (E) the training loop; they have no timestep and no guidance.

Deliberate deviation from the proposal's sequence: the proposal adds the guidance module after DDIM and the evaluation module and back-fills it into the baseline. Here guidance is part of the shared conditioning module from Phase 1, so every checkpoint supports guidance and nothing is retrained later; the guidance sweep itself runs in Phase 6.

### 1.3 Evaluation

Primary metric: TSTR (train a classifier on synthetic images, test on the real test set; the same protocol on real images gives the reference value). Secondary: TRTS (train on real, test on synthetic); distribution distance and fidelity/diversity metrics in the feature space of an independently trained encoder; a memorisation check against the training set; compute efficiency (parameter count, FLOPs, training time, generation time). All comparisons use the same training budget, the same guidance weight and three random seeds, reported as mean ± standard deviation; the guidance weight is additionally swept. Outputs: comparison tables and curves, and a code repository with reproduction scripts. The repository stays local for now; nothing in this plan needs a remote. Phase 8 adds no metric: E and F are scored by the same pipeline, their knobs (τ, ψ) are swept like w, and the VAE's likelihoods (ELBO, IWAE) are reported within its family only; Parzen-window estimates are not used (Theis et al. 2016).

### 1.4 Constraints

- MNIST only (28×28 grayscale, 10 classes). Everything runs on one GeForce RTX 5070 (12 GB) in minutes to tens of minutes per training run, so that three seeds and the full matrix (§6) are affordable.
- From scratch: models, samplers, losses and metrics are written in this repository with PyTorch primitives (§2.1).
- The Phase 8 networks use the typical scale of their family and are not parameter-matched to the U-Net; their parameter counts and FLOPs are recorded and the tables carry them.
- Not in scope: the integrated configuration (latent + DiT + Flow Matching) and everything in §8.

## 2. Ground rules

### 2.1 From-scratch policy

Allowed dependencies: `torch` (≥ 2.7, CUDA 12.8 build), `torchvision` (only `datasets.MNIST` and `utils.make_grid` / `utils.save_image`), `numpy`, `tqdm`, `matplotlib`, `pytest` (dev). Nothing else without approval.

Written in this repository, never imported from a library: sinusoidal timestep embedding, residual blocks, attention (explicit q/k/v matmul and softmax; `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` and `F.scaled_dot_product_attention` are not used), U-Net, DiT (patchify, adaLN-Zero, unpatchify), autoencoder, classifier CNN, noise schedule, DDPM / DDIM / Euler samplers, classifier-free guidance, Flow-Matching loss, EMA, Fréchet distance (eigendecomposition, no `scipy`), PRDC, the TSTR/TRTS harness, the memorisation check; for Phase 8 also spectral normalisation (power iteration; `nn.utils.spectral_norm` and `nn.utils.parametrizations` are not used), the class-dependent gain and bias of conditional BatchNorm, maxout, the continuous-Bernoulli log-density, the ELBO and the IWAE estimator, the hinge, non-saturating, minimax, R1 and orthogonal terms, the truncated-normal inverse CDF, the per-class Gaussian fit and the diagonal-GMM EM (`torch.distributions` is not used). Basic layers (`nn.Conv2d`, `nn.ConvTranspose2d`, `nn.Linear`, `nn.GroupNorm`, `nn.LayerNorm`, `nn.Embedding`, `nn.Dropout`, activations, `nn.BatchNorm2d` inside the classifier and, without affine parameters, inside the GAN generator's conditional BatchNorm) and `torch.utils.flop_counter.FlopCounterMode` are fine. No pretrained weights of any kind; the feature extractor used by the metrics is trained here on real MNIST (§4.7).

### 2.2 Conventions

1. Every file starts with a short comment stating its purpose.
2. Language: identifiers, CLI flags, JSON keys, log fields and this plan are English; prose in the repository (docstrings, comments, README, CHANGELOG, commit messages) is Traditional Chinese. To switch to English prose, change this line and `CLAUDE.md`; nothing else depends on it.
3. Plain, direct prose. No decorative symbols as status markers (no check marks, crosses, warning icons or emoji) anywhere.
4. One name per concept, everywhere; the names are fixed in §4.8.
5. Comments explain the modelling and measurement rationale for a first-year graduate student new to diffusion models: for each key step, what it does and why.
6. `CHANGELOG.md` is the single log. Every task adds one line in the same commit as the work: ``- `YYYY-MM-DD-NN` action — one sentence stating what was done and the conclusion, with numbers if there are any``. Sections `## YYYY-MM-DD`, newest first; `NN` counts that day's entries from `01`; `action` is one of `plan`, `add`, `debug`, `refactor`, `test`, `audit`. Work without its CHANGELOG line is unfinished. The dates are record identifiers, not a schedule.
7. Minimal change: build the minimal working version first, make it fully correct, then extend. Do not implement anything outside this plan without asking.
8. One task per commit where practical; the commit message carries the CHANGELOG line. Never commit weights, data or generated images (§3.3).
9. `CLAUDE.md` contains a pointer — read `plan.md`; §2 and §2.4 are binding — and a verbatim restatement of item 10, which governs `plan.md` and README themselves and so has to be readable before either is opened. Nothing else.
10. `plan.md` and README carry no result-dependent number or judgement unless `aggregate.py` generates it from `results/`. Interpretation of results lives in the CHANGELOG entry of the phase, dated and with the number of seeds it rests on, and in the stop-gate summary.

### 2.3 Reproducibility

1. Every results JSON carries the `metadata` block of §4.8. A number that cannot be traced to its parameters is not a result.
2. Training seeds are the integers 0, 1, 2. Every other seed is derived as `int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)` (32-bit, accepted by `torch`, `numpy` and `random`) from a string key naming the purpose and the cell (§4.8). Seeds are never hand-picked per cell.
3. Generation uses an explicit `torch.Generator` on the device seeded with the derived seed; training seeds `torch`, `numpy`, `random` and the DataLoader generator from the training seed. Bitwise reproducibility across GPUs is not required; seed provenance is.
4. Every number in a table or figure is produced by `scripts/aggregate.py` from JSON files under `results/`. Tables are never edited by hand.

### 2.4 Gates

1. Stop gate at the end of every phase. When the acceptance checks pass and the results and the CHANGELOG line are committed, the agent stops, gives the author the phase summary named in §5 (headline numbers, the figures the phase produced, every decision taken where the plan was silent, open questions), and ends with the question "Phase N is complete. Start Phase N+1 (name)?". It does not start the next phase until the author answers yes. While waiting it does nothing beyond the finished phase; fixing a problem the author reports in the finished phase needs no new approval. The answer is recorded as a `plan` line in the CHANGELOG. Phase 0 is the one exception and flows straight into Phase 1.
2. Cost gate. Any single invocation projected to exceed 2 GPU-hours (in practice the matrix run of Phase 6) needs a separate go-ahead. Before asking, run the dry run of `run_matrix.py`, which times one representative cell per family and prints the ETA; write the ETA into the CHANGELOG.
3. Long runs are resumable (a cell whose JSON exists is skipped; training checkpoints every epoch) and never overwrite an existing results JSON. If a cell must be recomputed, its old JSON **and its generated set (`generated/{cell_id}.pt` and `generated/{cell_id}.json`)** are deleted in a commit whose CHANGELOG line says why, then the cell is re-run. Deleting only the JSON would silently re-evaluate stale images under a new `git_commit`, so the generated-set sidecar records `git_commit` and `run_matrix.py` treats a set whose recorded commit differs from the current one as missing.

### 2.5 Tests

`pytest` under `tests/`, CPU-only. Unit tests run in under three minutes. One end-to-end smoke test (`tests/test_smoke.py`, marker `smoke`, under five minutes on CPU) runs train → generate → evaluate → aggregate in a temporary directory with the smoke profile defined once in `config.py`; every script exposes the profile as `--smoke`. Run all tests before every commit; extend the smoke test whenever a model or metric is added.

The smoke profile: 512 training images, 1 epoch, T = 50 with the β endpoints rescaled by the rule of §4.3 (2e-3 → 0.4, so √ᾱ̄_T ≈ 3e-3 as in the protocol and a schedule-indexing error still shows), 10 generated images per class, 10 sampler steps, TSTR for 2 epochs, PRDC with k = 5, memorisation against the 512 training images, EMA decay 0.9 (at 4 optimiser steps the protocol's 0.999 would leave the sampled weights 99.6 % initialisation), tiny networks: U-Net base channels 16, DiT d = 32 and N = 2, autoencoder channels 8/16/32 trained for 2 epochs, judge trained for 2 epochs on the fixture with the ≥ 99.0 % gate of §4.5 disabled; the Phase 8 networks are shrunk the same way (VAE and GAN channels 8/16, GAN budget 4 generator updates, IWAE k = 10, GMM K = 2; the exact values live in `config.py`'s smoke profile). All of it runs on the synthetic fixture of Phase 0, never on downloaded data, so a fresh clone passes without a network.

## 3. Environment and repository

### 3.1 Toolchain

- `uv` manages the environment; Python 3.12 (`.python-version`).
- PyTorch ≥ 2.7 and torchvision ≥ 0.22 from the `cu128` index. The RTX 5070 is a Blackwell GPU (compute capability 12.0, `sm_120`); wheels built for older CUDA versions fail at the first kernel launch. The NVIDIA driver must support CUDA 12.8.
- `scripts/env_check.py` prints torch / CUDA / cuDNN versions, GPU name, `torch.cuda.get_device_capability()`, `torch.cuda.get_arch_list()` and free VRAM, runs a small matmul and a convolution on the GPU, and exits non-zero if CUDA is unavailable or `sm_120` is not in the arch list. Run it first on a new machine.
- Numerics: fp32 with TF32 enabled. The `allow_tf32` flags are deprecated from PyTorch 2.9 on, so one `setup_numerics()` in `utils.py` sets `torch.backends.cuda.matmul.fp32_precision = "tf32"` and `torch.backends.cudnn.conv.fp32_precision = "tf32"`, falling back to the old flags only when the new attributes are absent (never both). Every script calls it at start. Batch 128 for training, batch 1000 for generation (2000 effective under guidance); if a generation batch does not fit, halve it and record the batch size in the metadata. On the reference machine the resolved environment is Python 3.12.13, torch 2.11.0+cu128, torchvision 0.26.0+cu128 (the newest the cu128 index carries for cp312 win_amd64), `sm_120` present in `get_arch_list()`.

`pyproject.toml`:

```toml
[project]
name = "genlab"
version = "0.1.0"
description = "MNIST 上的生成模型實作：DDPM 基準與四個單一變因軸向（DDIM／Flow Matching／LDM／DiT）及共用評估流程"
requires-python = ">=3.12"
dependencies = ["torch>=2.7", "torchvision>=0.22", "numpy", "tqdm", "matplotlib>=3.9"]

[dependency-groups]
dev = ["pytest"]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/genlab"]
```

`uv sync` installs the package in editable mode; scripts import `genlab` directly. `genlab` is a working name the author may change once, in Phase 0.

### 3.2 Layout

```
.
├── plan.md  CLAUDE.md  CHANGELOG.md  README.md
├── plan-vae-gan.md        # the Phase 8 proposal, a dated record with its interpretation; this file stays normative
├── IMPLEMENTATION.md      # code walkthrough as of v1.0 (Phase 7); not maintained by Phase 8
├── pyproject.toml  uv.lock  .python-version  .gitignore
├── src/genlab/
│   ├── config.py          # dataclasses (UNetConfig, DiTConfig, AEConfig, ClassifierConfig, TrainConfig, EvalConfig, VAEConfig, GANConfig, ...), smoke profile
│   ├── data.py            # MNIST download with fallback mirrors, [-1, 1] tensors, per-class subsets, seeded loaders, uint8 round trip
│   ├── registry.py        # the model table (Phase 8): how every model is built, loaded, sampled and shown; the only place a script asks "what is this model"
│   ├── nn/                # embeddings.py, blocks.py, unet.py, dit.py, autoencoder.py, classifier.py, vae.py, gan.py
│   ├── diffusion/         # schedule.py, cfg.py, ddpm.py, ddim.py, flow.py, latent.py
│   ├── baselines/         # samplers.py (direct, prior, gauss, gmm), density.py (per-class Gaussian, GMM by EM), vae.py (CB, ELBO, IWAE), gan.py (losses, regularisers)
│   ├── training.py        # shared loop: seeding, AdamW, grad clipping, EMA, checkpoints, resume, CSV log, timing
│   ├── training_gan.py    # GAN loop: two optimisers, n_dis, generator EMA, FD probe, standing statistics, resume
│   ├── generate.py        # generated set for one cell → uint8 file + sidecar JSON
│   ├── eval/              # classifier_metrics.py (TSTR, TRTS), feature_metrics.py (features, FD, PRDC), memorization.py, efficiency.py, report.py
│   ├── matrix.py          # cells of §6, cell ids, derived seeds
│   └── utils.py           # metadata block, JSON io, timing, image grids
├── scripts/               # env_check.py, model_report.py, reference.py, train.py, train_ae.py, train_vae.py, train_gan.py, sample.py, evaluate.py, run_matrix.py, figures.py, aggregate.py, reproduce.sh
├── tests/
├── results/               # cells/  train/  reference/  tables/  phase8/ (ablation/cells/, ablation/train/, vae_likelihood/)   (JSON and tables tracked)
├── figures/               # tracked
└── checkpoints/ data/ samples/ generated/   # ignored
```

### 3.3 Artifacts

Tracked: `results/**/*.json`, `results/tables/*`, `figures/**/*.png`, `figures/index.html`, `figures/figures_log.json`. Ignored: `checkpoints/`, `data/`, `samples/`, `generated/`, `figures/portable.html`, `*.pt`, `.venv/`.

Checkpoints: `checkpoints/{model}_s{train_seed}_last.pt` (overwritten every epoch; the resume point) and `checkpoints/{model}_s{train_seed}.pt` (written once at the end of the budget; used by sampling and evaluation), both holding `model`, `ema`, `optimizer`, `step`, `epoch`, `config`, `train_seed`; the autoencoder as `checkpoints/ae_s{train_seed}.pt` including `scale_factor`; the judge as `checkpoints/judge.pt`. The VAE checkpoint has the same layout (its `ema` is the final weights, §4.5). The GAN checkpoint keeps `model` and `ema` for the generator only, so that `load_ema_model` reads it like any other network, and adds `discriminator` and `optimizer_d`; its `ema` carries the standing statistics of §4.4. The 2014 MLP GAN (`cgan_mlp2014_pixel`) uses the same layout. The C-link setting has no checkpoint of its own: it reads `checkpoints/ae_s0.pt`. Generated sets: `generated/{cell_id}.pt` (uint8 images, int64 labels) with `generated/{cell_id}.json` (metadata, generation seconds, batch size). Sample grids from `sample.py` go to `samples/` unless `--out` names a path under `figures/`.

### 3.4 CLI contract

```
uv run python scripts/env_check.py
uv run python scripts/model_report.py --model ddpm_unet_pixel                 # → results/reference/unet_params.json
uv run python scripts/model_report.py --model ddpm_dit_pixel --match-unet     # → results/reference/dit_matching.json
uv run python scripts/reference.py --judge | --ceiling | --sanity | --floors | --binarise | --probe-null | --all   # judge, real ceiling, metric sanity, loss floors, binarisation references and the GAN probe null (Phase 8)
uv run python scripts/train.py --model ddpm_unet_pixel --train-seed 0 [--resume]
uv run python scripts/train_ae.py --train-seed 0
uv run python scripts/train_vae.py --model cvae_bern_pixel --train-seed 0 [--resume] [--likelihood [--iwae-k K]]   # Phase 8; variants of §6 by name
uv run python scripts/train_gan.py --model cgan_sn_pixel --train-seed 0 [--resume] [--gate]                          # Phase 8; also cgan_mlp2014_pixel and variants; --gate recomputes G-F(iii) from the stored fd_curve
uv run python scripts/sample.py --checkpoint checkpoints/ddpm_unet_pixel_s0.pt --sampler ddim --steps 50 --w 2.0 [--out PATH] [--model NAME]
uv run python scripts/evaluate.py --cell ddpm_unet_pixel-ddim50-w2.0-s0 [--ablation]
uv run python scripts/run_matrix.py --list | --dry-run | --run [--filter GLOB] | --missing [--ablation]
uv run python scripts/figures.py [--only ID]                                  # → the V-series figures, figures/figures_log.json
uv run python scripts/aggregate.py                                            # → results/tables/*, the F-series figures, figures/index.html
bash scripts/reproduce.sh [--dry-run] [--from STAGE]
uv run pytest [-m "not smoke"]
```

Every script accepts `--smoke`, prints its full configuration at start, writes its JSON at the end, and exits non-zero on any failed assertion. `run_matrix.py --run` skips cells whose JSON exists and generated sets that exist; there is no overwrite mode. `--ablation` switches `run_matrix.py` and `evaluate.py` to the ablation cells of §6, which are written under `results/phase8/ablation/`; without it the main matrix is the only thing either script touches.

## 4. Shared specifications (normative)

### 4.1 Data

MNIST through `torchvision.datasets.MNIST`, downloaded with fallback mirrors (md5-verified). Images are float tensors in [-1, 1] of shape (N, 1, 28, 28); labels int64 in 0–9. Train split 60,000, test split 10,000. `per_class_subset(split, n_per_class, seed)` returns a seeded, class-balanced subset. Generated sets are stored as uint8 and mapped back to [-1, 1] by the same code path as real data.

### 4.2 Class conditioning and classifier-free guidance

- One embedding table with 11 entries: classes 0–9 and the null token 10.
- Training: with probability `p_uncond = 0.1`, independently per sample, the label is replaced by the null token. This applies to all four trained models.
- Sampling: `guided = out_u + w * (out_c - out_u)`; `w = 1` is conditional only (the doubled forward pass is skipped), `w = 0` unconditional. This convention (`w = 1` means no guidance; `w = 1 + w_paper` in the CFG paper's notation) is used everywhere.
- The guided quantity is ε for DDPM / DDIM and the velocity v for Flow Matching. One function `guided_prediction(model, x, t, y, w)` in `diffusion/cfg.py` serves all samplers; conditional and unconditional inputs are concatenated along the batch dimension and evaluated in one forward pass.
- Sharpening knobs (Phase 8). Every family has one scalar that trades diversity for fidelity at sampling time and nowhere else: w for the diffusion models; the prior temperature τ for the VAE and the C-link priors (z ~ N(0, τ²I), τ = 1 is the model's own prior); the truncation threshold ψ for the GANs (every coordinate of z is drawn from the standard normal truncated to |z_i| ≤ ψ; ψ = ∞ is no truncation). The cell id names the knob (§4.8); the tables call all three "the knob" and never compare their values across families, only the metrics they produce. E and F have no null token and no guidance; their labels enter the networks directly (§4.4).

### 4.3 Noise schedule

Linear β from 1e-4 to 0.02 over T = 1000 steps. Whenever T departs from 1000 (only the smoke profile does), the endpoints scale with it as `beta_start = 1e-4 · (1000 / T)` and `beta_end = 0.02 · (1000 / T)`, so that ᾱ̄_T stays near zero and the forward process still reaches noise; holding the endpoints fixed at T = 50 would leave √ᾱ̄_T ≈ 0.78 and make the test blind to schedule-indexing errors. Precomputed: β_t, α_t, ᾱ_t, √ᾱ_t, √(1 − ᾱ_t), posterior mean coefficients and posterior variance β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t). `q_sample(x0, t, ε) = √ᾱ_t · x0 + √(1 − ᾱ_t) · ε`. Training draws integer timesteps uniformly from 0…T−1.

### 4.4 Models

U-Net (baseline, axes A, B, C). Initial conv; three resolution levels with channel multipliers (1, 2, 4) on `base_channels = 64`; two residual blocks per level on the down path and two on the up path, so the six pushed skips are consumed exactly (the initial conv's output is not a skip); GroupNorm(8) and SiLU; a sinusoidal timestep embedding passed through an MLP (256-d), plus the class embedding (256-d, null token included) added to the MLP output, the sum being the conditioning vector each residual block projects and adds to its hidden state; self-attention with 4 heads at the second level and in the bottleneck; skip connections by concatenation; strided-conv downsampling; nearest-neighbour upsampling followed by a conv. Output channels equal input channels; the network predicts ε (or v for axis B). `Upsample` interpolates to the spatial size of the skip tensor it is concatenated with, not to a fixed ×2, so one class works on 28×28 (levels 28 → 14 → 7) and on 7×7 (levels 7 → 4 → 2). Expected size about 12 M parameters; the measured count is recorded in `results/reference/unet_params.json` and is the target for DiT matching.

DiT (axis D). Input 1×28×28; patch size 2 gives 196 tokens of dimension 4; linear patch embedding to hidden size d; fixed 2-D sin-cos positional embedding (implemented in `nn/embeddings.py`); N blocks. Each block: adaLN-Zero modulation `Linear(d → 6d)` applied to `SiLU(c)` with `c = t_emb + y_emb`, producing (shift, scale, gate) for the attention branch and for the MLP branch; LayerNorm without affine parameters; explicit multi-head self-attention; MLP with ratio 4 and GELU. The gate projections and the final layer are zero-initialised, so every block is the identity and the network output is exactly zero at initialisation. Final layer: adaLN (shift, scale), linear map to `p·p·C`, unpatchify. Timestep embedding: sinusoidal 256-d followed by an MLP to d; class embedding with the null token. The network predicts ε only (no learned-variance head), so the objective is identical to the baseline's. Starting point d = 256, heads = 4, N = 10; N (or d) is adjusted in Phase 5 until the parameter count is within ±10 % of the measured U-Net count.

Autoencoder (axis C, stage 1). Encoder: conv 1 → 32 at 28×28, stride-2 conv to 64 at 14×14, stride-2 conv to 128 at 7×7, each followed by GroupNorm + SiLU and one residual block, then a 1×1 conv to 2·z_ch channels (μ, log σ²). Decoder mirrors the encoder. Latent: z_ch = 4 at 7×7 (196 numbers per image). The decoder is trained on a reparameterised sample `z = μ + σ · ε`. Loss per image: MSE summed over pixels plus β_kl · KL(N(μ, σ²) ‖ N(0, I)) summed over latent dimensions, averaged over the batch; β_kl = 1e-4. No perceptual loss, no discriminator. The decoder's last layer is linear (no tanh), since the loss is an MSE against targets already in [-1, 1]. After training, `scale_factor = 1 / std(z)` (one scalar over posterior-sampled latents of the training set, one seeded pass with `subset_seed = sha(f"ae_scale|s{train_seed}")`) is stored in the checkpoint. Diffusion training targets are posterior samples times `scale_factor`, drawn **on the fly at every optimiser step** with the autoencoder frozen in `eval()` under `torch.no_grad()`; the encoder forward is part of the diffusion loop and is therefore counted in axis C's `train_seconds`, while stage-1 cost stays separate in `ae_train_seconds`. At sampling time the decoder receives the sampler's output divided by `scale_factor`.

Classifier (judge, TSTR, TRTS). Three conv blocks (32, 64, 128 channels; BatchNorm, ReLU), max-pool after the first two only (28 → 14 → 7, the third block keeps 7×7), adaptive average pooling to 4×4, FC 2048 → 256 (ReLU) → dropout 0.5 → 10. Pooling three times would give 3×3 and make the adaptive pool an upsample, which adds nothing and would still report 128 · 4 · 4 = 2048. The 256-d activation after the ReLU, extracted in eval mode, is the feature space of §4.7. The same architecture serves as the judge (trained once on the full real training set) and as the fresh classifier of every TSTR cell.

VAE (setting E, `cvae_bern_pixel`; Phase 8). Class-conditional in the M2 form of Kingma et al. 2014: p(y) = 1/10, p(z) = N(0, I) with d_z = 20, decoder p(x | y, z), encoder q(z | x, y). Encoder: the image concatenated with 10 constant one-hot channels → conv 4×4 stride 2 (32) → conv 4×4 stride 2 (64) → conv 3×3 (128) → flatten → FC 256 → (μ, log σ²), GroupNorm(8) and SiLU as in `nn/blocks.py`. Decoder: z concatenated with `Embedding(10 → 10)(y)` → FC 256 → FC 128·7·7 → convT 4×4 stride 2 (64) → convT 4×4 stride 2 (32) → conv 3×3 (1) → logits ℓ; λ = σ(ℓ) is the decoder parameter. Likelihood of the main setting: Bernoulli on dynamically binarised data (Burda et al. 2016; the MNIST setting of Kingma et al. 2014, Tomczak & Welling 2018 and Vahdat & Kautz 2020): every batch draws x_b ~ Bernoulli(x) from the grey-scale intensities, the encoder sees 2x_b − 1 and the decoder is scored on x_b, so log p ≤ 0 and the ELBO is bounded; the optimum of the decoder mean is λ = E[x_b | z, y], the grey intensity itself, so the stored image of a generated sample, λ mapped to [-1, 1] by `to_pixels` before the single clamp of §4.6, stays in the grey-scale domain, and the two reference numbers `binarise_shift` and `binarise_ceiling` of §4.7 bound the residual domain shift. The continuous-Bernoulli likelihood (Loaiza-Ganem & Cunningham 2019), log p(x | λ) = x log λ + (1 − x) log(1 − λ) + log C(λ) with C(λ) = 2 atanh(1 − 2λ) / (1 − 2λ), C(1/2) = 2 and C(σ(ℓ)) = ℓ / tanh(ℓ/2) evaluated by its series for |ℓ| < 0.1, was the main setting until 2026-09-14 and is now the E-lik ablation `cvae_cb_pixel` (the name is kept, so its checkpoints, summaries and cell ids stay valid; its records moved from the main directories to `results/phase8/ablation/`, nothing was deleted): on data with atoms, and most MNIST pixels are exactly 0, log C(λ) → ∞ as λ → 0, the likelihood has no upper bound (Theis et al. 2016 §3.1; Loaiza-Ganem & Cunningham 2019 after Prop. 3), the reconstruction term swamps the KL and the aggregate posterior leaves the prior; the CHANGELOG entry of that decision carries the derivation and the numbers. The other E-lik variants pair a likelihood with a data representation: `cvae_bern_pixel_cbdeq` (CB on dequantised data, (x_int + u) / 256 with u ~ U[0, 1), Theis et al. 2016 §3.1), `cvae_bern_pixel_cbwarp` (CB on f_γ(x) = γ + (1 − 2γ) x with γ = 0.1, the warping of Loaiza-Ganem & Cunningham 2019 §5.2; samples are mapped back by f_γ⁻¹), `cvae_bern_pixel_sigma` (Gaussian with one global learned σ, Rybkin et al. 2021). Variants for the ablations of §6 change one of d_z, β (the KL weight), the likelihood/data pair, and nothing else. Fuse (§4.5): the training summary records the 99th percentile of |ℓ| and the per-pixel reconstruction log-likelihood on posterior-mean reconstructions of the test set; for the continuous likelihoods (CB, Gaussian) a value above 5 nats per pixel or |ℓ|₉₉ above 200 sets `degenerate_likelihood: true`, printed with the gate and never stopping a run, since the ablations must be able to show the divergence.

GAN (setting F, `cgan_sn_pixel`; Phase 8). DCGAN scale (Radford et al. 2016). Generator: z ∈ R¹²⁸ → FC 256·7·7 → conditional BatchNorm(y) → ReLU → convT 4×4 stride 2 (128) → CBN(y) → ReLU → convT 4×4 stride 2 (64) → CBN(y) → ReLU → conv 3×3 (1) → tanh. Conditional BatchNorm is `BatchNorm2d(affine=False)` followed by a per-class gain 1 + `Embedding(10, C)(y)` and bias `Embedding(10, C)(y)`, both tables zero-initialised. Discriminator (Miyato et al. 2018; Miyato & Koyama 2018): conv 4×4 stride 2 (64) → LeakyReLU 0.1 → conv 4×4 stride 2 (128) → LeakyReLU 0.1 → conv 3×3 (256) → LeakyReLU 0.1 → global average pooling φ ∈ R²⁵⁶ → D(x, y) = ψ(φ) + e_yᵀ V φ with ψ = `Linear(256 → 1)` and V = `Embedding(10, 256)`; every weight of the discriminator, the projection table included, is spectrally normalised (W̄ = W / σ(W), one power iteration per training forward with persistent vectors u and v, no update in eval mode, biases untouched); no BatchNorm in the discriminator. Weights N(0, 0.02). Standing statistics: the EMA generator's BatchNorm buffers are copies of the live generator's running statistics and do not match the averaged weights (Brock et al. 2019 App. C.1), so before the final checkpoint is written the EMA generator's running statistics are recomputed in train mode with cumulative averaging over `standing_stats_batches` batches of `batch_size` samples (z ~ N(0, I), labels rotating through the ten classes, seed `sha(f"standing|{model}|s{train_seed}")`), then stored in the checkpoint's `ema`; sampling is always in eval mode. Variants for the ablations change one of: the EMA (off), spectral normalisation (off), the loss (non-saturating), n_dis (1 or 5), the conditioning (z ⊕ `Embedding(y)` in the generator and concatenation in the discriminator), orthogonal regularisation of the generator (Brock et al. 2019 Eq. 3, off-diagonal form, β = 1e-4).

MLP GAN (diagnostic F0, `cgan_mlp2014_pixel`; Phase 8). Goodfellow et al. 2014 §5 with the conditional form of Mirza & Osindero 2014 §4.1: z ~ U[−1, 1]¹⁰⁰; generator z → 200 ReLU, y → 1000 ReLU, concatenation → 1200 ReLU → 784 sigmoid (output in [0, 1], mapped by `to_pixels`); discriminator x → maxout 240 units × 5 pieces, y → maxout 50 × 5, concatenation → maxout 240 × 4 → one logit; dropout 0.5 after the hidden layers of both networks; the discriminator sees images in [0, 1]. No spectral normalisation, no BatchNorm, no EMA. PyTorch default initialisation. Its ablation variants change one of: the loss (minimax, i.e. the original saturating form), the optimiser (Adam 2e-4 with β₁ = 0.5), an R1 penalty (Mescheder et al. 2018 Eq. 9, γ = 10, on every discriminator step).

### 4.5 Training budget (protocol constant)

Identical for the four diffusion networks: batch 128 with `drop_last`, 40 epochs over the 60,000 training images (18,720 optimiser steps), AdamW lr 2e-4, betas (0.9, 0.999), weight decay 0, no warm-up, gradient-norm clipping 1.0, EMA decay 0.999 updated every step, loss = mean squared error between prediction and target. Sampling and evaluation always use the EMA weights. Checkpoint every epoch to `_last.pt` and once at the end to `{model}_s{seed}.pt`; `--resume` continues from `_last.pt`. The training log is a CSV of per-step loss and per-epoch wall-clock; `results/train/{model}_s{seed}.json` summarises it (final loss, mean loss of the last epoch, total seconds, steps, metadata), and adds `loss_curve` (the mean loss per 100 optimiser steps, 188 values for the full budget, with `loss_curve_stride = 100`), `peak_vram_bytes`, and `snapshot_epochs`. The loss curve is accumulated in memory during training, not read back from the CSV, and it is part of the resumable state, since after an interruption the earlier per-step losses are no longer in memory. `snapshot_epochs` are the epochs at which the training-progress grids of V9 (§4.10) are sampled, {1, 2, 5, 10, 20, 40} at `w_main`, written to `samples/{model}_s{seed}/epoch_{e}.png`. The snapshot hook must not change the run it observes: it draws from its own `torch.Generator`, saves and restores the global RNG state around itself, is excluded from `total_seconds`, and returns the model to `train()` afterwards. Without those, the sentence that follows fails silently and a network can no longer be reproduced from its seed. Data order, initialisation, timestep draws, noise and label dropping all derive from the training seed.

Autoencoder: batch 128, 30 epochs, Adam lr 1e-3, no EMA; its training time is reported separately and added to the axis C total. Judge: full real training set, 20 epochs, Adam lr 1e-3 with cosine decay, batch 64, seed 12345; test accuracy must be at least 99.0 %.

VAE (setting E; Phase 8): the shared loop of `training.py` with the same budget (batch 128 with `drop_last`, 40 epochs, 18,720 steps), AdamW lr 1e-3 with weight decay 0 (which is Adam), betas (0.9, 0.999), no gradient clipping (`grad_clip = None`: the per-image negative ELBO sums 784 pixel terms and is of order 100 nats, so a norm clip at 1.0 would clip nearly every step and turn Adam into normalised-gradient descent), no EMA (`ema_decay = 0`, so the `ema` weights written to the checkpoint are the final weights and every downstream reader is unchanged), no label dropping. Loss: negative ELBO per image (reconstruction summed over pixels plus β · KL summed over latent dimensions, β = 1, L = 1), averaged over the batch. The summary JSON has the fields of the diffusion summary plus `params_encoder`, `params_decoder`, `likelihood`, `data`, `beta`, `d_z`, the fuse fields `logits_p99`, `reconstruction_log_prob_per_pixel`, `degenerate_likelihood` (§4.4) and the `gate` block of G-E(ii). Deviations from Kingma & Welling 2014 recorded in the CHANGELOG: Adam instead of Adagrad, convolutions instead of a 500-unit MLP, batch 128 instead of 100, dynamic binarisation (Burda et al. 2016) instead of a Bernoulli scored on the grey intensities, M2 conditioning instead of an unconditional model.

GAN (setting F; Phase 8): its own loop, `training_gan.py`, reusing the EMA, loss-curve, snapshot, seeding and checkpoint helpers of `training.py`. Budget: 18,720 generator updates, the same number of parameter updates as every other network. An epoch is 468 generator updates, so 40 epochs cover the budget and `snapshot_epochs`, the per-epoch checkpoint and `loss_curve` keep their meaning; with n_dis = 2 and a fresh real batch for every discriminator step, one epoch is exactly two passes over the 60,000 training images (the data iterator re-permutes when exhausted and stores its position for resume). Per generator update: n_dis discriminator steps, each on 128 real images and 128 generated ones whose labels are the real batch's labels, then one generator step on a fresh z with the labels of the last real batch; hinge loss; Adam lr 2e-4, betas (0.0, 0.9) for both networks; no gradient clipping; generator EMA 0.999 from the first step. Random streams: data order from `data|{model}|s{seed}`, every z and the dropout of F0 from `noise|{model}|s{seed}` and the saved global RNG state, so that a resumed run is the same trajectory. The training summary records `loss_curve` (generator) and `loss_curve_d`, `params` (generator) and `params_discriminator`, `n_dis`, `standing_stats`, and `fd_curve`: once per epoch, under the same protection as the snapshot hook (own generator seeded `sha(f"fd_probe|{model}|s{seed}")`, EMA generator, global RNG saved and restored, excluded from `total_seconds`), 2,000 images (200 per class, the same z every epoch, so the curve is paired) are generated, passed through the uint8 round trip and the judge, and their FD to the cached features of the real test set is recorded. The probe is a convergence diagnostic for the gate of §5; its values are 2,000 against 10,000 and are never compared with cell FDs. The summary also records `fd_stability` (the window statistics of gate G-F(iii) of §5, judged against `results/reference/probe_null.json`), `probe_fd_floor` (the 2,000-against-2,000 FD floor of `metric_sanity.json`, the level a converged probe cannot go below), `probe_fd_last10_mean` and `probe_uses_ema` (the probe always evaluates the EMA shadow, which for F0 with `ema_decay = 0` is the live generator); `train_gan.py --gate` recomputes these four from the stored `fd_curve` and writes them back. F0 (`cgan_mlp2014_pixel`): the same loop with k = 1 (one discriminator step per generator update), batch 100, SGD with momentum interpolated linearly from 0.5 to 0.7 over the 18,720 updates and learning rate 0.1 · 1.00004^(−t) (Mirza & Osindero's floor of 1e-6 is not reached within this budget; the CHANGELOG records the final value), non-saturating generator loss, no EMA; an epoch is again 468 generator updates.

### 4.6 Samplers and generation

| Name | Used by | Definition | Steps in the protocol |
|---|---|---|---|
| `ancestral` | baseline, axis C, axis D | DDPM reverse process: posterior mean from ε̂, plus √β̃_t · z for t > 0 | 1000 |
| `ddim` | axis A (baseline weights) | Song et al. update with η = 0 on a uniform timestep subsequence (linspace over 0…T−1, rounded, de-duplicated, descending; the last step maps to ᾱ = 1) | 10, 20, 50, 100 |
| `euler` | axis B | Euler integration of dx/dt = v̂(x, t) from t = 0 (noise) to t = 1 (data) with uniform step 1/N | 10, 20, 50, 100 |
| `direct` | F, F0 | One generator call G(z, y). z has every coordinate drawn from the standard normal truncated to |z_i| ≤ ψ through the inverse CDF, z = √2 · erfinv((2u − 1) · erf(ψ/√2)) with u ~ U(0, 1) from the generator (u clamped away from 0 and 1); ψ = ∞ reduces to the standard normal through the same formula. Brock et al. resample instead; the inverse CDF is used here because it keeps the u draws, and therefore the images, paired across ψ | 1 |
| `prior` | E, C-link | z = τ · ε with ε ~ N(0, I) from the generator, decoded once; paired across τ by construction. For C-link, z is in the autoencoder's own latent space (the KL term regularises it toward N(0, I)) and is decoded without the `scale_factor`; the `prior` cell of C-link is unconditional | 1 |
| `gauss` | C-link, E (ablation) | One full-covariance Gaussian per class, fitted on the posterior means of the training images of that class (float64, unbiased covariance plus a ridge of 1e-6, sampled through the Cholesky factor), decoded once. Not paired with `prior` | 1 |
| `gmm` | E, C-link | One diagonal Gaussian mixture per class with K components, fitted by EM on the same posterior means (k-means++ initialisation, 100 iterations, variance floor 1e-4, an emptied component is re-seeded at the worst-explained point), sampled by component then Gaussian. The fits are made at generation time from the training set with seed `sha(f"fit|{model}|s{train_seed}")` (§4.8), so nothing is cached. Not paired with `prior` | 1 |

NFE per image = steps × (2 if w ≠ 1 else 1) for the diffusion samplers and 1 for the one-shot samplers, whose cell ids carry steps = 1. The one-shot samplers take the same `(shape, labels, knob value, generator, device)` call as the others, with the knob value in the slot the diffusion samplers use for w. Samplers never clip x̂0 or intermediate states, and they never clamp their own output: clamping to [-1, 1] and the uint8 quantisation happen once in `generate.py`, on the **pixel** tensor, which for axis C means after unscale and decode, and for the sigmoid outputs of E and F0 after the affine map 2λ − 1 (the `to_pixels` hook; the tanh output of F is already in [-1, 1]). For these three families `clip_fraction` is identically 0 and is recorded as such. Clamping a sampler's output would truncate a latent whose `scale_factor` makes it roughly unit-variance, saturating the 31.7 % of coordinates with |z| > 1 and degrading axis C in a way no legibility check would catch. Every sampler takes an explicit `shape` and an optional initial tensor `x_init` (default: Gaussian noise of that shape from the generator), since it cannot know whether it is in pixel or latent space. Generation batch 1000; outputs are quantised to uint8 and saved with labels (§3.3); each set holds exactly 1000 images per class unless `--smoke`. Generation wall-clock is measured around the sampler call only.

Latent models: `LatentWrapper` exposes `encode(x, sample=True)` (posterior sample, or the mean with `sample=False`) followed by the scale factor, lets any sampler run in latent space, and applies unscale and `decode`. Samplers do not know whether they are in pixel or latent space.

Flow Matching: path `x_t = (1 − t) · x_0 + t · x_1` with `x_0 ~ N(0, I)` and `x_1` the data, `t ~ U[0, 1)`; target velocity `u = x_1 − x_0`; loss `‖v_θ(x_t, t, y) − u‖²`. The U-Net receives `t · 1000` as the input to its sinusoidal embedding (the embedding accepts float input). Euler: `x ← x + (1/N) · guided_v(x, t, y, w)` for t = 0, 1/N, …, (N−1)/N.

### 4.7 Evaluation protocol (protocol constants)

Input: one generated set (10,000 images, 1000 per class). Output: one cell JSON (§4.8).

1. TSTR (primary). Train a fresh classifier on the generated set: 20 epochs, Adam lr 1e-3 with cosine decay, batch 64, seed derived from the cell. Report accuracy on the real test set, overall and per class, plus the confusion matrix. Reference lines, computed once by `scripts/reference.py --ceiling`: the real ceiling (the same protocol on a real training subset of 1000 per class, indices 0, 1, 2, mean ± std) and the judge's test accuracy.

**Reading rule for TSTR.** The real ceiling and its std are read from `results/reference/real_ceiling.json`; that std comes from three subset/classifier draws, contains no training-seed variance, and is a lower bound on cell-to-cell noise. TSTR on MNIST is close to saturation, so a TSTR difference is interpreted only against the std over the three training seeds of Phase 6; single-seed differences are reported as provisional and never as findings. A small difference between configurations is not evidence of a bug, and a large one is not evidence of a bug either: correctness is established by the tests and the sanity numbers, never by the size of a difference. Comparisons follow the targets of §1.2: axis B is compared with DDIM at matched steps, not with the ancestral baseline. Changing the dataset or the resolution to widen the range is out of scope (§8).
2. TRTS. Judge accuracy on the generated set with the conditioning labels as ground truth, overall and per class. Reference: judge accuracy on the real test set.
3. Feature-space metrics in the judge's 256-d space. FD between the generated set and the real test set: means and covariances in float64; the trace of the matrix square root through the symmetric sandwich Σ_r^{1/2} Σ_g Σ_r^{1/2}. Building Σ_r^{1/2} needs eigenvectors, so it uses `torch.linalg.eigh` (eigenvalues clamped at 0, then V diag(√λ) Vᵀ); the sandwich's eigenvalues then come from `torch.linalg.eigvalsh`, also clamped at 0 before the square root, because a rank-deficient Σ passed directly in (the unit tests, and smoke mode where 100 samples span at most 99 of 256 dimensions) puts the smallest eigenvalues within a few orders of magnitude of the float64 error floor. The ridge 1e-6 is added inside `feature_stats`, so `frechet_distance(μ1, Σ1, μ2, Σ2)` is exact for the statistics it is given. The reported finite-sample floor is the 10,000-vs-10,000 real-vs-real row of `--ceiling`, not the 5,000-vs-5,000 row of `--sanity`, whose bias is about twice as large. PRDC (precision, recall, density, coverage) per class with k = 5 against the real test images of that class. NND_k is the distance to the k-th nearest **other** reference point (self excluded) and membership uses `≤`; this convention makes density of two identical sets exactly (k + 1) / k = 1.2, whereas including self would give 1.0, a 20 % shift in the fidelity column that does not cancel across cells. The four top-level scalars in the schema are the unweighted mean of the ten per-class values; no pooled 10,000-vs-10,000 PRDC is computed. Density is the fidelity number and coverage the diversity number in the tables. Per-class reference sets are the real test images, which run from 892 (class 5) to 1135 (class 1) against exactly 1000 generated, so per-class radii are not exactly comparable across classes; the class mean is, and it is the same convention in every cell. Caveat carried into every table caption: relative numbers in an MNIST-specific, classifier-derived feature space, not comparable with published Inception-FID or DINO-based values. An unconditional cell (only the `prior` sampler of C-link) has no requested labels: its `tstr` and `trts` blocks are null, its per-class PRDC uses the judge's predicted class of each generated image as its class, and `features.prdc.labels_source` records `"judge"` (every other cell records `"conditioning"`); the cell keeps every key of §4.8 and `aggregate.py` treats the null blocks as missing.
4. Memorisation. For every generated image, the L2 distance in pixel space ([0, 1] scale) to its nearest neighbour in the 60,000 training images, computed in chunks on the GPU. Threshold τ_mem = the 1st percentile of the same distances for **one half** of the real test set (5,000 images, split by a seeded permutation); the null rate is then measured on the **other half**. Calibrating and reporting on the same 5,000 images would make the null exactly 1.00 % by construction, so neither the sanity number nor the unit test could fail even with the wrong units or the wrong split; split-half makes "about 1 %" falsifiable at a binomial 1σ of √(0.01 · 0.99 / 5000) = 0.14 pp. Report `mem_rate` = the fraction of generated images below τ_mem, the minimum and the median distance. Captions call this the train-set proximity rate and note the guidance confound: CFG at large w sharpens toward prototypical digits, which sit closer to the dense core of the training set, so `mem_rate` rises with w for reasons unrelated to copying. For cells with `w = w_main` and `train_seed = 0` only, also record `memorization.nearest`, the 16 closest `[gen_index, train_index, distance]` triples; across the matrix that is 11 cells (the ddim and euler step families each contribute three beyond the five main-configuration cells). The corresponding figure `figures/memorization/{cell_id}.png` (V12 of §4.10) is drawn by `figures.py` from those indices and the stored set, not here: `evaluate.py` records numbers, it does not draw. The full distance histogram goes to `memorization.hist` (§4.8).
5. Efficiency. Parameter count of the diffusion network, plus `params_ae` and `params_decoder` for axis C (the main table's parameter column stays the diffusion network, with the autoencoder in an adjacent axis-C-only column, so that the parameter and the time conventions agree); forward FLOPs of one network call at batch 1 via `FlopCounterMode` (axis C: diffusion network and decoder separately, and the per-image total accounting for NFE); NFE per image; training seconds for the shared budget (axis C adds the autoencoder); generation seconds for the 10,000-image set and per image; GPU name. For E, F and F0 the network is the sampling network (the VAE decoder, the generator): `params` and `gflops_forward` are its, NFE is 1, and the encoder's and discriminator's parameter counts live in the training summary; for C-link `params` and `gflops_forward` are the autoencoder decoder's (the same numbers axis C reports as `params_decoder` and `gflops_decoder`), `params_ae` is filled, and `train_seconds` is null (nothing was trained for it; `ae_train_seconds` is filled).

Guidance grid and main weight: `w_grid = {1.0, 1.5, 2.0, 3.0, 5.0, 8.0}`, `w_main = 2.0`. The main table compares all models at `w_main`; the curves use `w_grid`. Knob grids of Phase 8: `tau_grid = {0.5, 0.7, 0.85, 1.0, 1.2}`, `tau_main = 1.0`; `psi_grid = {0.5, 1.0, 1.5, 2.0, ∞}`, `psi_main = ∞`. The main table shows E at `tau_main` and F at `psi_main`; the ablation cells of §6 use the main value and one sharpened value, `ablation_tau = 0.7` and `ablation_psi = 1.0`.

### 4.8 Names, cell ids, seeds, schema

Models: `ddpm_unet_pixel`, `fm_unet_pixel`, `ddpm_unet_latent`, `ddpm_dit_pixel`; from Phase 8 also `cvae_bern_pixel` (E), `cgan_sn_pixel` (F), `cgan_mlp2014_pixel` (F0) and `ae_prior_latent` (C-link: no network of its own, it reads `checkpoints/ae_s0.pt` for every train seed; it is not called `ae_s0` because a model name may not carry the `_s{seed}` suffix that checkpoint names append). Ablation variants of §6 are model names too, formed as `{base}_{variant}` (e.g. `cvae_bern_pixel_dz2`, `cgan_sn_pixel_noema`); each has its own checkpoints and training summary, and `registry.py` maps it to its base model plus the one overridden setting. The one exception is `cvae_cb_pixel`, the continuous-Bernoulli variant of E, which keeps the name it had as the main model of E until 2026-09-14 so that its checkpoints, summaries and cell ids stay valid (its records live under `results/phase8/ablation/`; nothing was deleted). Samplers: `ancestral`, `ddim`, `euler`, `direct`, `prior`, `gauss`, `gmm`. Cell id: `{model}-{sampler}{steps}-{knob}{value}-s{train_seed}` with `knob ∈ {w, tau, psi}` fixed by the sampler (`w` for `ancestral`/`ddim`/`euler`, `tau` for `prior`/`gauss`/`gmm`, `psi` for `direct`), `value` printed with the fewest exact decimals, one where one suffices and two otherwise (`tau0.85`; every Phase 6 value has one), or `inf` (only for `psi`), and steps = 1 for the one-shot samplers, e.g. `ddpm_unet_pixel-ancestral1000-w2.0-s0`, `fm_unet_pixel-euler50-w1.0-s2`, `cvae_bern_pixel-prior1-tau1.0-s0`, `cvae_bern_pixel-gmm1-tau1.0-s1` (the `gauss` and `gmm` samplers have no knob; their ids carry `tau1.0` so that the grammar has one shape), `cgan_sn_pixel-direct1-psiinf-s1`, `cgan_mlp2014_pixel-direct1-psiinf-s2`, `ae_prior_latent-gauss1-tau1.0-s0`. Model names match `[a-z][a-z0-9_]*`; the hyphen is the only field separator and sampler names are letters only, so the id still parses unambiguously. The 108 ids of Phases 2–6 are unchanged. Fixed names: `judge`, `real_ceiling`, `fd`, `density`, `coverage`, `mem_rate`, `nfe`, `train_seed`, `gen_seed`, `tstr_seed`, `w`, `knob`, `knob_value`, `steps`, `cell`, `axis` (baseline, A, B, C, D, E, F, F0, C-link). The axis follows from the (model, sampler) pair and is tabulated here because it is not derivable from anything else: (`ddpm_unet_pixel`, `ancestral`) is baseline, (`ddpm_unet_pixel`, `ddim`) is A, (`fm_unet_pixel`, `euler`) is B, (`ddpm_unet_latent`, `ancestral`) is C, (`ddpm_dit_pixel`, `ancestral`) is D, (`cvae_cb_pixel`, `prior`/`gmm`/`gauss`) is E, (`cgan_sn_pixel`, `direct`) is F, (`cgan_mlp2014_pixel`, `direct`) is F0, (`ae_prior_latent`, `prior`/`gauss`/`gmm`) is C-link; a variant inherits the axis of its base. Because the knob value is printed with at most two decimals, constructing a cell id asserts that the printed string reads back as exactly the value; without it a run at w = 2.125 would collide with the w = 2.12 id and, under the never-overwrite rule, be silently skipped and inherit the other cell's numbers.

Seeds: `train_seed ∈ {0, 1, 2}`. All three latent models use `ae_s0`, so axis C's spread measures the diffusion stage alone and its ± columns mean the same thing as every other row; stage-1 variance is deliberately not measured, and the README says so. `gen_seed = sha(f"gen|{model}|s{train_seed}")` — one noise draw per trained network, shared across the step and the w grids, so that the deterministic samplers' curves are paired and the point-to-point differences are not contaminated by Monte-Carlo noise of the same order as the finite-sample FD floor; for E and F the same seed is shared across the τ and ψ grids for the same reason (§4.6). `tstr_seed = sha("tstr|" + cell_id)` still varies per cell. Real ceiling index s: `subset_seed = sha(f"real_ceiling|subset|{s}")`, `tstr_seed = sha(f"real_ceiling|tstr|{s}")` — the index is interpolated, otherwise all three indices coincide and the ceiling's standard deviation is identically zero. Judge seed 12345. Phase 8: `fit_seed = sha(f"fit|{model}|s{train_seed}")` for the `gauss`/`gmm` fits (recorded as `metadata.seeds.fit`, null in every other cell), `sha(f"standing|{model}|s{train_seed}")` for the standing statistics, `sha(f"fd_probe|{model}|s{train_seed}")` for the FD probe, `sha(f"iwae|{model}|s{train_seed}")` for the importance samples and `sha("iwae|binarize")` for the one binarisation of the test set used by the Bernoulli variant's likelihood.

Cell JSON, `results/cells/{cell_id}.json`:

```
{
  "cell_id", "model", "axis", "sampler", "steps", "w", "knob", "knob_value", "train_seed", "valid",
  "metadata": {"start_timestamp", "end_timestamp", "argv", "git_commit", "torch", "cuda", "cudnn", "gpu",
               "config", "seeds": {"train", "gen", "tstr", "fit"}, "checkpoint", "generated_file"},
  "generation":   {"clip_fraction", "max_abs", "nonfinite_count", "peak_vram_bytes", "generation_batch",
                   "generation_seconds", "generation_seconds_per_image"},
  "tstr":         {"accuracy", "per_class", "confusion", "train_accuracy"},
  "trts":         {"accuracy", "per_class", "confusion", "errors"},
  "features":     {"fd", "prdc": {"precision", "recall", "density", "coverage", "k", "per_class", "labels_source"}},
  "memorization": {"tau", "mem_rate", "min_dist", "median_dist", "hist", "nearest"},
  "efficiency":   {"params", "params_ae", "params_decoder", "gflops_forward", "gflops_decoder", "nfe", "train_seconds", "ae_train_seconds",
                   "gen_seconds", "gen_seconds_per_image"}
}
```

The blocks that are not self-explanatory:

- `knob` and `knob_value` (Phase 8) name the sharpening knob of §4.2 and its value; `w` keeps its meaning and is null when the knob is not w. Since JSON has no infinity, `knob_value` is null at ψ = ∞ and every reader recovers the value by parsing `cell_id`, which is the primary key anyway; the 108 JSONs written before Phase 8 lack the two keys and are read the same way (never hand-edited, §2.4 item 3).

- `generation` records what the single clamp of §4.6 cost. `clip_fraction` is the fraction of pre-clamp output values that lie **more than one uint8 level (2/255) outside** [-1, 1], `max_abs` the largest pre-clamp absolute value, `nonfinite_count` the non-finite values before quantisation, `peak_vram_bytes` the peak over the generation (null on CPU). All three tensor statistics are computed in `generate.py` on the pre-clamp **pixel** tensor — after `to_pixels`, which for axis C is unscale and decode, and before `to_uint8` — accumulated over the generation batches, and written to the sidecar `generated/{cell_id}.json`. Because `generated/` is not tracked, `eval/report.py` copies the block into the cell JSON. `generation_batch` lives here rather than in `metadata`, since it is a property of the generation and the sidecar already records it. The threshold on `clip_fraction` is one quantisation level rather than the bound itself, because MNIST's black background sits exactly at −1.0: counting every value outside [-1, 1] gives 43–66 % on every configuration, 97–99 % of it background rather than strokes, with a median excursion of 2e-3 — a quarter of one level, so those pixels quantise identically whether they are clamped or not and the clamp costs nothing. Counting only excursions beyond one level gives 0.012 to 0.140 over the same configurations, an eleven-fold spread, and the number then reads directly as the fraction of pixels whose stored value the clamp actually changed. This is the second correction of the same trap: the first version of the statistic counted uint8 values of 0 or 255 and was likewise swamped by the background.
- `valid` is `true` unless `nonfinite_count > 0`. An invalid cell keeps its JSON and its metrics, but `aggregate.py` excludes it from every table and figure and lists it separately in `figures/index.html`; `run_matrix.py --missing` lists invalid cells as well. Without the flag a diverged cell enters a table as an ordinary number.
- `trts.confusion` is 10×10 with rows the requested class and columns the judge prediction, so that a generator drawing one digit as another is visible and not merely counted. `trts.errors` holds up to 48 `[index, requested, predicted]` triples in index order — 48 is what V11 draws.
- `memorization.hist` counts over 64 fixed bins, **0 to 8** in [0, 1]-scale L2 units, whose edges are defined once in `config.py`; values beyond the last edge fall into the last bin. Measured on real MNIST, test-to-train nearest-neighbour distances run from 0.83 to 8.20 with τ_mem at about 1.26, so 64 bins over 0 to 16 would leave 35 of them permanently empty and would resolve the calibration region with about 5 bins, where 0 to 8 uses 55 of the 64. Output that overflows the range is not digit-like at all (uniform noise sits near 15, a white image near 21) and is already caught by `valid`, `max_abs` and `min_dist`, so the last bin is a clean "this model draws noise" signal rather than a lost measurement. The edges are fixed once: changing them later invalidates comparison across cells. `mem_rate` alone cannot show whether a shift is a few near-copies or a whole-distribution drift; the histogram can.

Phase 8 records outside the cell JSONs: `results/phase8/vae_likelihood/{model}_s{train_seed}.json` (test-set ELBO as mean nats per image with its reconstruction and KL terms recorded separately, the IWAE-k class-marginal log p(x) = log Σ_y (1/10) p(x | y) with the k used, and the KL of the per-class aggregate posterior, approximated by a diagonal Gaussian from the posterior means and variances of the training set, to N(0, I), the number that explains why prior sampling fails while posterior-fitted sampling works; evaluated on the data representation of the model, the dynamically binarised test set for the main model, so that its number is comparable with the literature; `k` and the seeds are recorded; a non-protocol k adds the suffix `_k{k}` to the file name); `results/phase8/ablation/cells/{cell_id}.json` with the cell schema above and `results/phase8/ablation/train/{model}_s{train_seed}.json` for the variant networks; `results/train/{model}_s{train_seed}.json` for the VAE and GAN networks of the main matrix with the extra fields of §4.5.

Reference JSONs in `results/reference/`: `judge.json`, `real_ceiling.json`, `metric_sanity.json`, `loss_floors.json`, `unet_params.json`, `dit_matching.json`, and from Phase 8 `binarise_shift.json` and `binarise_ceiling.json` (`reference.py --binarise`): the FD, PRDC and judge accuracy of the once-binarised real test set against the grey real test set, the domain-shift floor of the E family in the judge's space, and the TSTR ceiling of dynamically binarised real training images (the subsets and seeds of `real_ceiling`, plus one binarisation seed per index) with its gap to the grey ceiling; the main table and the captions that show E cite both. `probe_null.json` (`reference.py --probe-null`): the null distribution of the GAN probe of §4.5 — the real test set stays the fixed reference, 200 sequences of 10 independent 2,000-image subsets of the real training set play the epochs of a perfect generator, and for each sequence the two window statistics of gate G-F(iii) are computed; the file carries their medians and 95th percentiles, the mean and standard deviation of the null FDs, the 2,000-against-2,000 floor copied from `metric_sanity.json`, the base threshold, the null factor and the resulting threshold. `loss_floors.json` (from `reference.py --floors`) carries the content-blind floor of each training target — `eps_pixel`, `eps_latent`, `velocity_pixel`, each with `floor`, `per_coordinate_variance_mean` and `constant_fraction` — plus `definition`, `mean_alpha_bar` and `t_grid`. It is the only reference that needs no judge; `eps_latent` is null until `ae_s0.pt` exists, so the `ae` stage of `reproduce.sh` re-runs it. `metric_sanity.json` additionally carries `null_hist`, the test-to-train nearest-neighbour distances of the half of the test set on which the null rate is **measured** (item 4 of §4.7 calibrates τ_mem on one half and measures on the other), over the same 64 bins, so that the histogram and the reported null rate describe the same images; and `fd_floor`, the FD between disjoint real test subsets of n ∈ {500, 1000, 2000, 5000} images, mean over 3 seeded draws. `fd_floor` is the same FD function applied to real data, a reference value, not a metric. Training summaries in `results/train/`. Tables in `results/tables/`, figures in `figures/`.

### 4.9 Protocol constants (changed only by the author)

T = 1000 with linear β 1e-4 → 0.02; `p_uncond = 0.1`; `w_grid`, `w_main = 2.0`; step grid {10, 20, 50, 100}; the training budget of §4.5; EMA 0.999; the U-Net configuration of §4.4; DiT tolerance ±10 %; `z_ch = 4`, `β_kl = 1e-4`; 1000 generated images per class; the TSTR recipe; PRDC k = 5; memorisation percentile 1 with split-half calibration; the memorisation histogram binning (`mem_hist_bins = 64`, `mem_hist_max = 8.0`), since changing the edges invalidates comparison across cells; one shared autoencoder `ae_s0` for all three axis C seeds; training seeds {0, 1, 2}; the real test set as the reference set for FD and PRDC.

Phase 8: the E configuration of §4.4 (d_z = 20, β = 1, L = 1, Bernoulli on dynamically binarised data; γ = 0.1 for the warped CB variant; the fuse thresholds of 5 nats per pixel and |ℓ|₉₉ = 200) and its recipe of §4.5 (Adam 1e-3, no clipping, no EMA, the shared budget); `tau_grid`, `tau_main = 1.0`; the GMM (K = 10, EM 100 iterations, variance floor 1e-4); the IWAE k = 1000; the F configuration of §4.4 (z ∈ R¹²⁸, hinge, projection, conditional BatchNorm, spectral normalisation) and its recipe of §4.5 (Adam 2e-4 with betas (0.0, 0.9), n_dis = 2, 18,720 generator updates, an epoch of 468 updates, generator EMA 0.999, standing statistics over 100 batches of 128, the FD probe of 2,000 images); the window, base threshold, null factor and null repetitions of gate G-F(iii) (the last 10 epochs, 0.10, 1.5, 200); `psi_grid`, `psi_main = ∞`; the F0 recipe of §4.5; `ablation_tau = 0.7`, `ablation_psi = 1.0`; one shared `ae_s0` for C-link; the gates G-E and G-F of §5; the derived-seed keys of §4.8.

### 4.10 Records, figures and the viewing page

Every figure of the project is catalogued here. Nothing beyond this catalogue is produced (§8). No new metric is introduced: every figure re-presents numbers or images the pipeline already produces, or is a by-product of sampling with a fixed noise. Nothing is published; the viewing page is a local file.

1. Two producers, strictly separated. `scripts/aggregate.py` reads only `results/` and writes the tables, the F-series figures and `figures/index.html`; it never loads a checkpoint or a generated set. `scripts/figures.py` writes the V-series figures from checkpoints, generated sets, the autoencoder and the cell JSONs under `results/cells/` (V11 needs `trts.errors`, V12 needs `memorization.nearest`, V2 needs the list of cells); it computes no metric. The invariant is the direction of the dependency, not the file list: no number in a table comes from anything but `results/`, and no image comes from anything but a stored generated set or a checkpoint.
2. Every figure has the fixed file name of the catalogue and a caption written by the script from JSON metadata (model, sampler, steps, w, seed, and the visualisation sampler when it differs from the protocol sampler). Captions are Traditional Chinese prose (§2.2 item 2) and live in `figures/index.html` and in the figure's entry in `figures/figures_log.json`; a caption is never rendered into the PNG. matplotlib's default font carries no CJK glyph, and the only Chinese fonts on the reference machine are Windows system fonts, so a caption baked into a PNG would render as empty boxes or would stop reproducing on a fresh clone elsewhere, which breaks §9 item 6. Text inside a PNG is limited to short numeric or ASCII labels: `w=2.0`, `50 steps`, `t=900`, `epoch 10`.
3. Visualisation sampling uses DDIM-50 for ε-models (baseline, latent, DiT; DDIM applies to any ε-model) and Euler-50 for Flow Matching, unless the figure is about the sampler itself (V5, V6). For E the visualisation sampler is `prior` at `tau_main`, for F and F0 `direct` at `psi_main`, for C-link `gmm`; they have no other sampler and never enter DDIM. Captions state the sampler. Figure-only noise is drawn once per figure from `sha("figure|{figure_id}")` (§2.3 item 2); the three pixel-space models share it; the latent model has a different tensor shape and draws its own from the same seed, and the caption says so; E and F draw their z from the same seed in their own shapes.
4. Cost: one full regeneration of the V-series stays under 15 GPU-minutes. `figures.py` writes `figures/figures_log.json` (figure id, inputs, seed, wall-clock, caption).
5. Two tiers of image figure, because a caption and a class label cannot be drawn at 28 px:
   - Plain grids (V1, V2, V3, V7, V12) carry no text. They go through `utils.save_image_grid` at native 28-px resolution without upscaling.
   - Labelled figures (V4, V5, V6, V8, V9, V10, V11) are unreadable without a column or row label (the w value, the step count, t, the interpolation fraction and the block's sampler, the epoch, the requested and judged class). They are composed with matplotlib, `imshow(..., interpolation="nearest")` and integer upscaling only; the labels sit on the axes, never on the pixels. V8's latent channels keep the nearest upscaling it already specifies.

   `index.html` renders the first tier with `image-rendering: pixelated`. Tracked PNG under `figures/` stays below 40 MB.
6. `figures.py --smoke` produces every V figure whose inputs exist at the current phase — V7 needs four models, V8 the autoencoder, V9 training snapshots, so the set grows with the phases; `aggregate.py` on the smoke JSONs produces every F figure and the index. The smoke profile sets `snapshot_epochs = (1,)`, since it trains one epoch. Tests: after the smoke run every file the current phase promises exists, and every `src` and `href` in `index.html` resolves to an existing file.
7. Both scripts accept `--only ID` (regenerate one figure) and are idempotent. Idempotence needs an explicit exception to §2.4 item 3: that rule protects the results JSONs (`results/cells/`, `results/train/`, `results/reference/`), whose numbers must keep their provenance. Everything under `figures/` and `results/tables/`, `figures_log.json` and `index.html` included, is derived and is written with `write_json(..., overwrite=True)` or its equivalent.

**F-series, from JSON only (`aggregate.py`).**

| Id | File | Content | First available |
|---|---|---|---|
| F1 | `guidance_sweep.png` | Six panels versus w: TSTR, TRTS, FD, density, coverage, generalisation gap (`train_accuracy − TSTR`). One line per main configuration (baseline ancestral1000, ddim50, euler50, latent ancestral1000, DiT ancestral1000); error bars = std over training seeds; real ceiling and judge references as horizontal lines where they apply. | Phase 2 (partial); Phase 6 (full) |
| F2 | `steps.png` | Three panels versus steps (log x): TSTR, FD, generation seconds per image. DDIM on the baseline weights and Euler on the Flow-Matching weights at `w_main`; ancestral-1000 as a horizontal reference in the first two panels. The caption carries the caveat of §1.2 axis B: the objective, the probability path and the integrator change together. | Phase 2 (DDIM); Phase 4 (Euler) |
| F3 | `quality_vs_compute.png` | Two panels: TSTR and FD versus GFLOPs per image (log x), one point per configuration at `w_main` (main configurations and the step variants), marker by model, label = sampler and steps; real ceiling as a horizontal line. Answers which technique buys the most quality per unit of compute. | Phase 2 |
| F4 | `confusion.png` | Two rows × five columns. Row 1: TSTR confusion matrices (seed 0, `w_main`) of the five main configurations, rows normalised, cells ≥ 1 % annotated. Row 2: TRTS confusion matrices (requested class versus judge prediction). Shows which digits a generator draws badly and which it draws as another digit. | Phase 2 (baseline, DDIM); Phase 6 (all) |
| F5 | `per_class.png` | Two panels (TSTR, TRTS): grouped bars per class for the five main configurations, mean over seeds; the per-class real ceiling and judge accuracy as markers. | Phase 2 |
| F6 | `loss_curves.png` | Four panels, one per model, `loss_curve` of every seed, log y. Each panel carries a dashed line at its own content-blind floor, read from `results/reference/loss_floors.json` (baseline and DiT share `eps_pixel`, the latent model uses `eps_latent`, Flow Matching uses `velocity_pixel`). The caption is generated by `aggregate.py` from that file and `results/train/*.json`; every number in it is computed, none is written here. Rendered in Traditional Chinese per rule 2, carrying exactly this content: "Dashed lines are the content-blind floor of each panel: the MSE of the best predictor that is linear in x_t and knows only each coordinate's marginal mean and variance, averaged over coordinates and t ({eps_pixel} for ε in pixel space, {eps_latent} for ε in latent space, {velocity_pixel} for velocity in pixel space; DiT shares the baseline's floor). Final losses reach {ratio_baseline}, {ratio_latent}, {ratio_fm} and {ratio_dit} of their own floor. This ratio measures how much structure beyond the marginals the target has, not model quality: a target that is exactly N(0, I) per coordinate sits at 100 % for a perfect model. Levels are comparable only between panels with the same target and space (baseline and DiT). {constant_fraction} of the pixel coordinates are constant across the training set, where ε is exactly recoverable from x_t, which is why the pixel ε floor lies far below mean ᾱ ({mean_alpha_bar}); the KL regulariser pushes the latent toward N(0, I) and removes the structure that makes ε predictable." | Phase 4 (floors and the figure); all four panels in Phase 6 |
| F7 | `memorization_hist.png` | Five panels (main configurations, seed 0): histogram of generated-to-train nearest-neighbour distances over the null histogram (test-to-train), τ_mem marked, `mem_rate` in the title. | Phase 2 |
| F8 | `fd_floor.png` | FD real-versus-real as a function of n (from `fd_floor`), with the five main configurations' FD as horizontal lines. The curve must carry the n = 10,000 operating point as well, taken from the real-vs-real row of `real_ceiling.json`: the cells compare 10,000 generated against 10,000 real, and §4.7 item 3 names that row as the reported floor, the 5,000 row of `--sanity` having about twice the bias. The caption notes that the 10,000 point is a train subset against the test set while the rest are test against test. | Phase 2 |
| F9 | `coverage_tstr_all_families.png` | One panel, coverage on x and TSTR on y, seed means with std bars: the five main diffusion configurations along `w_grid`, E `prior` along `tau_grid`, E `gmm`, F along `psi_grid`, F0, and the `gauss` and `gmm` cells of C-link (the unconditional `prior` cell has no TSTR and is omitted); marker by family, the knob value as a short label. The question it draws is whether the three knobs trace one curve. The real ceiling and the real-vs-real coverage as reference lines. | Phase 8 |
| F10 | `density_coverage_all_families.png` | The same series with density on y (the fidelity/diversity plane of §4.7); the real-vs-real point marked. | Phase 8 |

F1–F8 keep their five diffusion configurations; E and F appear only in F9, F10 and the tables. Tables of Phase 8, written by `aggregate.py` from `results/` alone: `results/tables/main_table.{md,csv}` gain the rows E (`prior` at `tau_main`) and F (`direct` at `psi_main`) with a knob column, and `main_table.md` carries a second table, the unsharpened operating point: the same seven rows plus F0 and the three C-link samplers, each at the identity value of its knob (w = 1, τ = 1, ψ = ∞; §4.2), the six metric columns as mean ± std over seeds, followed by one computed line giving, for the diffusion configurations, the range of seed-mean TRTS and coverage at w = 1 against `w_main`, so that the fidelity-for-diversity trade of sharpening (Dhariwal & Nichol 2021; Stein et al. 2023) is read off the numbers rather than asserted (machine-readable as `results/tables/unsharpened.csv`); `results/tables/equivalent_w.{md,csv}` gives, for every τ of E and every ψ of F, the w at which the baseline DDPM's seed-mean coverage curve over `w_grid` takes the same coverage (piecewise-linear inverse; outside the baseline's range the entry is "—"); `results/tables/ablation.{md,csv}` lists the 47 ablation cells (variant, base, the overridden setting, sampler, knob, value, seed, the six metrics) with the base configuration's cells as reference rows; `results/tables/vae_likelihood.md` lists `results/phase8/vae_likelihood/*.json`. Per-class PRDC values (`prdc.per_class`) are shown as a table in `index.html`, not as a figure. An `epoch_seconds` figure is not built; the numbers are recorded and `aggregate.py` prints a warning when the maximum epoch time exceeds 1.3 × the median.

**V-series, from checkpoints and generated sets (`figures.py`).**

| Id | File | Content | GPU | First available |
|---|---|---|---|---|
| V1 | `samples_{model}_{knob}{value}.png` | 10 classes × 8 images taken from the stored generated set of the main cell (seed 0); the file name carries the main knob value (`w2.0` for the diffusion models, `tau1.0` for E and C-link, `psiinf` for F and F0). One file per model of §4.8: four until Phase 8, eight after it. | none | Phase 2 (baseline), then per axis; E, F, F0, C-link in Phase 8 |
| V2 | `cells/{cell_id}.png` | 10 classes × 6 images from every cell's stored set. One file per cell of the main matrix (108, then 147), the complete visual record of the matrix; linked from the cell browser. Ablation cells get no V2. | none | Phase 2 onward, all in Phase 6; the Phase 8 cells in Phase 8 |
| V3 | `real_vs_generated.png` | Ten columns (classes); blocks of four rows: real test images, then each model's main cell (seed 0). All from stored sets. Eight model blocks after Phase 8. | none | Phase 2 (real + baseline), then per axis |
| V4 | `guidance_visual_{model}.png` | Ten rows (one fixed x_T per class) × seven columns, w ∈ {0, 1, 1.5, 2, 3, 5, 8}, same noise across columns. Shows what guidance does to an image; w = 0 is the unconditional branch. Four files. | about 1 min total | Phase 1F (baseline), then per axis |
| V5 | `steps_visual.png` | Same x_T; rows: five classes for DDIM on the baseline and the same five for Euler on Flow Matching; columns: 10, 20, 50, 100 steps. The caption states that the shared tensor is x_T for DDIM and x_0 for Euler: the same Gaussian draw, at opposite ends of the path. | under 30 s | Phase 2 (DDIM rows); Phase 4 (Euler rows) |
| V6 | `trajectory_{model}.png` | Ten rows (classes); columns: snapshots along one run of the protocol sampler. Baseline and DiT: ancestral-1000 at t = 999, 900, …, 100, 0. Latent: ancestral-1000 in latent space, each snapshot decoded. Flow Matching: Euler-100 at t = 0, 0.1, …, 1. Four files. | about 1 min total | Phase 1F (baseline), then per axis |
| V7 | `same_noise_models.png` | Columns: baseline, Flow Matching, DiT (shared x_T) and latent (own noise, stated in the caption); rows: 10 classes × 2 samples. The single-variable design as one picture. | under 30 s | Phase 5 |
| V8 | `ae_reconstruction.png` | Ten rows (one test image per class); columns: original, reconstruction, absolute error (shared scale), and the four latent channels (7×7, nearest upscaling, per-channel min–max). | none | Phase 3 |
| V9 | `training_progress_{model}.png` | Columns = `snapshot_epochs` {1, 2, 5, 10, 20, 40}; each column a 10 × 4 grid sampled during training at `w_main` (E: `tau_main`; F, F0: `psi_main`) with the figure noise and the visualisation sampler. Grids are written by `training.py` (and `training_gan.py`) to `samples/{model}_s{seed}/epoch_{e}.png` (ignored); `figures.py` composes the lowest seed that has snapshots, and the caption states the seed. Four files, seven after Phase 8 (C-link trains nothing). | seconds per snapshot | Phase 6; E, F, F0 in Phase 8 |
| V10 | `interpolation.png` | Spherical interpolation between two x_T, eight columns, five class rows, DDIM-50 on the baseline; a second block with the same endpoints through Euler-50 on Flow Matching. Spherical rather than linear because the mass of a high-dimensional Gaussian sits on a shell of radius √d, so a linear midpoint keeps only about 0.71 of that norm and lands where the model never trained. Illustrates that a deterministic sampler maps noise to images continuously. | about 10 s | Phase 1F (baseline block); Phase 4 (Flow block) |
| V11 | `failure_gallery_{model}.png` | Up to 48 images of the main cell that the judge misclassifies (`trts.errors`), each titled with the requested and the judged class; all of them if fewer; a one-line image saying there were no judge errors if none. Four files; seven after Phase 8 (the unconditional C-link cell has no `trts`, so C-link's gallery uses its `gmm` cell). | none | Phase 2 (baseline), then per axis |
| V12 | `memorization/{cell_id}.png` | The 16 closest (generated, training) pairs of every seed-0 cell at its main knob value, drawn from `memorization.nearest` and the stored sets. Eleven files; eighteen after Phase 8 (E `prior` and `gmm`, F, F0, the three C-link cells). | none | Phase 2 onward |

**The viewing page, `figures/index.html` (`aggregate.py`).** One local page, relative paths only, no external resources, no JavaScript needed, inline CSS only. Prose is Traditional Chinese; the page carries every figure caption, since the PNGs do not (rule 2). Sections in order: header (git commit, generation timestamp, number of valid and invalid cells); main table; F figures with captions; V figures grouped by axis (baseline, A, B, C, D, and from Phase 8 E, F, F0, C-link) with captions; cell browser (one row per cell: the `all_cells.csv` columns, validity, a link to its V2 thumbnail and, for main cells, links to V11 and V12); the Phase 8 tables (equivalent w, ablation, VAE likelihood); reference numbers (judge, real ceiling, metric sanity including `fd_floor`); per-class PRDC table for the main configurations. Opened with a browser from the local file system. `aggregate.py` writes a second serialisation of the same page, `figures/portable.html`, in which every image is inlined as a base64 data URI: one self-contained file that can be carried to another device — a phone, say — and opened offline. It has no external resources either, and it is not tracked (§3.3), since it is regenerated from `figures/` on every run and would otherwise put several megabytes of duplicated data into each commit. Both serialisations declare a mobile viewport; without it a phone renders the page at desktop width and scales the whole thing down.

## 5. Phases

Cells evaluated during Phases 2–5 are ordinary matrix cells (§6) written to `results/cells/`; the matrix run of Phase 6 skips them. `scripts/aggregate.py` always writes `results/tables/all_cells.csv` (every cell JSON, one row each) and `results/tables/main_table.md` (whatever main-configuration cells exist so far, with the reference rows), so the phase summaries quote those files. Every phase summary at a stop gate also includes the figures that phase produced (§4.10).

### Phase 0: Bootstrap

Goal: an installable, testable empty project on the RTX 5070.

1. Initialise git; create the layout of §3.2 (empty modules with header comments), `pyproject.toml`, `.python-version`, `.gitignore`; `uv sync`; commit `uv.lock`.
2. `CLAUDE.md` (pointer, §2.2 item 9), `CHANGELOG.md` with its header and the first `plan` line, `README.md` stub (purpose, environment, commands).
3. `scripts/env_check.py`; run it on the target machine.
4. `config.py` (defaults of §4 and the smoke profile), `utils.py` (metadata block), `matrix.py` (cell ids, derived seeds). Tests: seed derivation is deterministic and distinct for distinct keys; the metadata block has every key of §4.8; `tests/conftest.py` provides a small synthetic MNIST-like fixture so unit tests never download data.

Acceptance: `env_check.py` passes and prints `sm_120`; `uv run pytest` green; one commit per task with its CHANGELOG line. No stop; continue with Phase 1.

### Phase 1: Shared modules and the baseline DDPM

Goal: a class-conditional DDPM on MNIST, trained with the shared loop, sampled with ancestral sampling, guidance available.

1. `data.py` (§4.1). Tests: value range and shapes, subset balance and determinism, uint8 round trip.
2. `nn/embeddings.py`, `nn/blocks.py`, `nn/unet.py` (§4.4); `scripts/model_report.py`. Tests: output shape equals input shape for (B, 1, 28, 28) and (B, 4, 7, 7); the attention block equals a naive per-head loop. Run `model_report.py --model ddpm_unet_pixel` → `results/reference/unet_params.json`.
3. `diffusion/schedule.py`, `diffusion/ddpm.py` (loss, `ancestral_sample`), `diffusion/cfg.py`. Tests: ᾱ strictly decreasing with ᾱ_0 = 1 − β_0; posterior variance non-negative; `q_sample` with a supplied ε reproduces `√ᾱ_t · x0 + √(1 − ᾱ_t) · ε` for t ∈ {0, T − 1}; guidance with `w = 1` equals the conditional forward, `w = 0` the unconditional, `w = 3` equals `u + 3 (c − u)` from two separate passes.
4. `training.py`, `scripts/train.py` (§4.5). Tests: a two-epoch smoke training on the fixture is deterministic for the same seed and, interrupted after one epoch and resumed, reaches the same step count; EMA after one update equals `decay · old + (1 − decay) · new`.
5. `generate.py`, `scripts/sample.py` (10×8 class grid). Tests: a generated set round-trips through the loader; the same `gen_seed` gives identical uint8 output on CPU.
6. `nn/classifier.py`, `scripts/reference.py --judge` → `checkpoints/judge.pt`, `results/reference/judge.json`.
7. Train the baseline with `train_seed = 0` and the full budget; grids at w ∈ {1, 2, 5}; sanity check: judge accuracy on 1000 generated images at `w = 2`.
8. `tests/test_smoke.py`: train → generate → judge accuracy with the smoke profile.

Acceptance: all tests green including the smoke test; judge test accuracy ≥ 99.0 %; `results/train/ddpm_unet_pixel_s0.json` written; grids show legible digits of the requested classes; judge accuracy on the sanity set ≥ 95 %; `checkpoints/ddpm_unet_pixel_s0.pt` holds EMA weights and the configuration.

Stop: post final loss, training wall-clock, parameter count, the three grids, the sanity accuracy, and any decision taken where the plan was silent; ask "Phase 1 (baseline DDPM) is complete. Start Phase 1F (records and the first figures)?".

### Phase 1F: Records and the first figures

Goal: the schema fields and the two figure producers, with the three baseline figures that need only the baseline checkpoint and a deterministic sampler.

1. `diffusion/ddim.py` with its tests (the tests are those listed under Phase 2 task 1). It sits here rather than in Phase 2 because §4.10 rule 3 makes DDIM-50 the visualisation sampler of every ε-model, and V10 cannot fall back to a stochastic sampler, so V4 and V10 both need it. `scripts/sample.py` gains `ddim` in its sampler list.
2. The schema fields of §4.5 and §4.8 whose producers already exist: the `generation` block in `generate.py`, `loss_curve`, `peak_vram_bytes` and the `snapshot_epochs` hook in `training.py`, and the new constants in `config.py` (the memorisation histogram bins, `snapshot_epochs`, the visualisation sampler and its w). Tests: `clip_fraction` and `max_abs` on a synthetic tensor with known out-of-range entries equal the known values; `nonfinite_count` catches an injected NaN; `loss_curve` has 188 entries for the full budget and the right count under `--smoke`, and survives an interrupted run; the snapshot hook restores the global RNG state, restores it even when the callback raises, and leaves the training trajectory unchanged.
3. `scripts/figures.py`: a registry of the catalogue (figure id → producer, required inputs), `--only`, `--smoke`, the log; producers for V4, V6 and V10 (baseline block).
4. `scripts/aggregate.py`: the `figures/index.html` skeleton, listing whatever exists. Tests: every `src` and `href` resolves and none is an external resource.
5. Retrain `ddpm_unet_pixel_s0`, which predates the snapshot hook, so that all twelve networks carry the same training fields. Its results JSON and its per-step CSV are deleted first in a commit that says why: `training.py` appends to the CSV and writes a header only when the file is absent, so retraining over the old file would leave one mixture of two runs.

The remaining fields of §4.8 — `valid`, `trts.confusion`, `trts.errors`, `memorization.hist`, `memorization.nearest` — and `null_hist` and `fd_floor` in `results/reference/metric_sanity.json` belong to Phase 2, because `eval/report.py`, `eval/memorization.py` and `reference.py --sanity` do not exist before it.

Acceptance: tests green; V4, V6 and V10 exist for the baseline and are legible; the smoke run produces them from the smoke checkpoint; `index.html` opens and every link resolves.

Stop: post the three figures and the retrained numbers; ask "Phase 1F (records and the first figures) is complete. Start Phase 2 (axis A DDIM and the evaluation module)?".

### Phase 2: Axis A (DDIM) and the evaluation module

Goal: DDIM on the baseline weights, the complete evaluation pipeline, and the first comparison.

1. The remaining record fields of §4.8, now that their producers are written: `valid`, `trts.confusion`, `trts.errors`, `memorization.hist` and `memorization.nearest` in `eval/report.py` and `eval/memorization.py`, and `null_hist` and `fd_floor` in `reference.py --sanity`. Tests: `memorization.hist` sums to the number of generated images; an injected NaN sets `valid = false`; an invalid cell is excluded from every table.
2. `eval/classifier_metrics.py`, `eval/feature_metrics.py`, `eval/memorization.py`, `eval/efficiency.py`, `eval/report.py`, `scripts/evaluate.py` (cell id → generate if missing → evaluate → JSON). Tests: FD of identical statistics is 0, and FD between two Gaussians given as (μ, Σ) with diagonal Σ equals `‖μ1 − μ2‖² + Σ_i (σ1,i − σ2,i)²` with σ_i = √Σ_ii (relative tolerance 1e-6); PRDC of identical sets gives precision = recall = coverage = 1 and density = (k + 1) / k = 1.2 exactly; a purely shrunken set raises precision while lowering coverage and recall (the mode-collapse signature) and a purely shifted set lowers precision, the two tested separately because together they cancel and pin no metric's sign; TSTR on a real 1000-per-class copy lands near the real ceiling and near 10 % with shuffled labels; TRTS on that copy lands near the judge's real test accuracy and near 10 % with shuffled labels; memorisation flags 100 % when the generated set is a copy of training images and about 1 % when it is the calibration set itself; `FlopCounterMode` on `Linear(in, out)` at batch 1 reports `2 · in · out`; TSTR on the fixture runs end to end; the JSON has every key of §4.8.
3. `scripts/reference.py --ceiling` → `results/reference/real_ceiling.json` (real ceiling mean ± std, judge references, and a real-vs-real row: real training subset of 1000 per class against the real test set for FD and PRDC); `--sanity` → `results/reference/metric_sanity.json` (FD real-vs-real on disjoint halves of the test set, FD noise-vs-real, PRDC real-vs-real, memorisation rate of the test set).
4. Evaluate `ddpm_unet_pixel-ancestral1000-w2.0-s0` and `ddpm_unet_pixel-ddim{10,20,50,100}-w2.0-s0`; first version of `scripts/aggregate.py`.
5. Extend the smoke test with DDIM sampling and `evaluate.py --smoke`.
6. Figures (§4.10): V1 for the baseline, V2 for every evaluated cell, V3 (real and baseline blocks), V5 (DDIM rows), V11 (baseline), V12, and F1–F5, F7, F8 for the cells that exist; the index gains its sections.

Acceptance: tests green; reference and sanity JSONs committed (real-vs-real FD small, noise-vs-real FD large, real-vs-real PRDC near 1); the five cells exist in `all_cells.csv`; DDIM at 100 steps is within 2 pp of ancestral on TSTR (if not, verify the subsequence, the ᾱ indexing and the η = 1 identity first; if those hold, record the gap as a result); generation seconds fall with the step count.

Stop: post the five rows, the real ceiling and the sanity numbers; ask "Phase 2 (axis A and the evaluation module) is complete. Start Phase 3 (axis C, latent diffusion)?".

### Phase 3: Axis C, latent diffusion

Goal: KL-regularised autoencoder, then DDPM on its latent with the baseline U-Net configuration.

1. `nn/autoencoder.py`, `scripts/train_ae.py` → `checkpoints/ae_s0.pt`, `results/train/ae_s0.json` (test-set reconstruction MSE and PSNR, latent std, KL term, training seconds). Tests: encode and decode shapes; the KL closed form is 0 for μ = 0 and log σ² = 0 and matches a hand computation for a random case.
2. Reconstruction gate, on `ae_s0`, which is the only autoencoder the matrix uses: TSTR of a real training subset passed through `encode(sample=True)` → decode (the sampling path decodes sample-like latents, so the gate must too) within 1.0 pp of the real ceiling; judge accuracy on reconstructed test images within 0.5 pp of the judge's real test accuracy. If the gate fails, stop and report the numbers with a proposed `β_kl` or epoch count; both are protocol constants, so the author decides; then retrain once and re-run the gate.
3. `diffusion/latent.py`. The latent U-Net uses the baseline `UNetConfig` with `in_channels = out_channels = 4`. Tests: encode (mean) → unscale → decode reproduces the autoencoder's own mean reconstruction; a forward on (B, 4, 7, 7) returns (B, 4, 7, 7).
4. Train `ddpm_unet_latent`, `train_seed = 0`; grid; evaluate `ddpm_unet_latent-ancestral1000-w2.0-s0` (efficiency reports network and decoder FLOPs separately, plus autoencoder training seconds).
5. Extend the smoke test with a tiny autoencoder and latent model.
6. Figures (§4.10): V8, and V1–V4, V6, V11 for the latent model.

Acceptance: gate passed and recorded; the latent model produces legible class-conditional digits; the cell JSON is complete; per-image FLOPs of the latent model are below the baseline's (ratio in the CHANGELOG).

Stop: post the gate numbers, the grid and the latent row next to the baseline row; ask "Phase 3 (axis C, latent diffusion) is complete. Start Phase 4 (axis B, Flow Matching)?".

### Phase 4: Axis B, Flow Matching

Goal: the same U-Net trained with the Flow-Matching objective and sampled with Euler, compared with DDIM at matched steps.

1. `diffusion/flow.py` (§4.6). Tests: with a stand-in model returning the exact constant velocity `x1 − x0` and `x_init = x0`, Euler in float64 with N ∈ {1, 10, 50} recovers `x1` to 1e-6; NFE equals steps × (2 if w ≠ 1 else 1); the loss at the true velocity is 0.
2. Train `fm_unet_pixel`, `train_seed = 0`.
3. Evaluate `fm_unet_pixel-euler{10,20,50,100}-w2.0-s0`.
4. Extend the smoke test with a tiny Flow-Matching model.
5. Figures (§4.10): the Euler rows of V5, the Flow block of V10, the Euler line of F2, and V1–V4, V6, V11 for Flow Matching.

Acceptance: tests green; Flow Matching at 100 steps gives legible digits with TRTS ≥ 95 %; the four rows exist.

Stop: post the DDIM and Euler rows side by side per step count; ask "Phase 4 (axis B, Flow Matching) is complete. Start Phase 5 (axis D, DiT)?".

### Phase 5: Axis D, DiT backbone

Goal: a parameter-matched DiT trained with the DDPM objective in pixel space, compared with the U-Net baseline.

1. `nn/dit.py` (§4.4). Tests: `unpatchify(patchify(x))` equals x; at initialisation each block is the identity and the network output is exactly zero; output shape (B, 1, 28, 28); attention matches a naive per-head implementation.
2. `model_report.py --model ddpm_dit_pixel --match-unet`: keep d = 256, heads = 4, p = 2 and choose N so that `|params_DiT − params_UNet| / params_UNet ≤ 0.10` (adjust d only if no N lands inside, and say so); candidates with parameter counts and GFLOPs go to `results/reference/dit_matching.json`; the chosen configuration becomes the default `DiTConfig`.
3. Train `ddpm_dit_pixel`, `train_seed = 0`, with the shared recipe (no separate tuning; if training diverges, report and ask).
4. Evaluate `ddpm_dit_pixel-ancestral1000-w2.0-s0`.
5. Extend the smoke test with a tiny DiT.
6. Figures (§4.10): V7, and V1–V4, V6, V11 for DiT.

Acceptance: tests green; the match is within tolerance and recorded; DiT gives legible digits with TRTS ≥ 95 %; the row exists.

Stop: post the matching record and the DiT row next to the baseline row; ask "Phase 5 (axis D, DiT) is complete. Start Phase 6 (the full experiment matrix)?".

### Phase 6: Full experiment matrix

Goal: every cell of §6 for three training seeds; tables with mean ± std; guidance and step curves.

1. `scripts/run_matrix.py` over `matrix.py`: `--list`, `--dry-run` (checks which checkpoints, generated sets and cell JSONs exist, times one representative cell per family, prints the ETA per family and in total), `--run`, `--filter`, `--missing`. Tests: exactly 108 cells, unique ids, every id parses back into its fields.
2. Train the missing networks: `train_seed ∈ {1, 2}` for all four models. No further autoencoders: per §4.8 all three axis C seeds share `ae_s0`.
3. Dry run; write the ETA into the CHANGELOG; ask the author for the cost go-ahead (§2.4 item 2). If the ETA is unacceptable, the author trims `w_grid` for the ancestral families (for example to {1, 2, 3, 5}); the `w_main` cells are never trimmed.
4. `run_matrix.py --run`; it survives interruption and continues where it stopped when invoked again.
5. Final `scripts/aggregate.py`, reading only `results/cells/`, `results/train/` and `results/reference/`: `results/tables/main_table.{md,csv}` (rows: baseline ancestral1000, ddim50, euler50, latent ancestral1000, DiT ancestral1000 at `w_main`, plus the real-ceiling and real-vs-real rows; columns: TSTR, TRTS, FD, density, coverage, mem_rate as mean ± std over three seeds, then parameters, GFLOPs per image, NFE, training seconds, generation seconds per 10,000 images); `results/tables/all_cells.csv`; every F figure of §4.10 and `figures/index.html`. Captions carry the caveat of §4.7 item 3.
6. `scripts/figures.py` over the whole catalogue: V2 for all 108 cells, V9 (which needs the training snapshots of §4.5) and F6, plus V1 for the four models — taken from the stored generated sets rather than resampled, so that the grid shows the very images the metrics scored.

Acceptance: `run_matrix.py --missing` prints nothing; one `aggregate.py` call regenerates every table and every F figure from `results/` alone, and one `figures.py` call regenerates every V figure; the catalogue of §4.10 is complete; total GPU-hours in the CHANGELOG.

Stop: post the main table, F1, F2 and the GPU-hours; ask "Phase 6 (the full matrix) is complete. Start Phase 7 (consolidation)?".

### Phase 7: Consolidation and reproduction

Goal: a clean repository that reproduces every number from a fresh clone.

1. Gap check: `run_matrix.py --missing`; re-run anything missing; re-run any cell whose JSON lacks keys of §4.8 (fix the writer first, never hand-edit).
2. `scripts/reproduce.sh` with the stages `env` → `reference` (judge, `model_report` for both backbones, ceiling, sanity, `--floors`) → `ae` (ending with a second `--floors`, which needs `ae_s0.pt` for `eps_latent`) → `train` → `matrix` → `figures` → `aggregate`; `--dry-run` prints the stages and ETAs, `--from STAGE` resumes.
3. Cleanup: names as in §4.8, header comment in every file, dead code removed, docstrings that explain the rationale; `uv run pytest` green; `uv.lock` current.
4. README: purpose and design, environment (RTX 5070 and the cu128 note), commands, the main table, F1 and F2 inline, a link to `figures/index.html` (opened locally), the reproduction guide with the measured total time, the metric caveats, the list of what was not built (§8).
5. Local tag `v1.0`; CHANGELOG `audit` line (cells, seeds, GPU-hours, number of tests). No remote, no publication.

Acceptance: a fresh local clone passes `uv run pytest` including the smoke test; `reproduce.sh --dry-run` lists all stages with ETAs; every number in the README traces to a JSON under `results/`; every item of §9 holds.

Stop: post the §9 checklist with evidence for each item and wait. (Phase 8 was added afterwards, by the proposal `plan-vae-gan.md`; the author's approval is recorded as a `plan` line in the CHANGELOG.)

### Phase 8: Historical baselines, VAE and GAN

Goal: settings E and F of §1.2, the diagnostics F0 and C-link, their knob sweeps and ablations, all scored by the pipeline of §4.7 without any new metric, and the cross-family tables and figures of §4.10.

The order below is fixed; every task is one commit with its CHANGELOG line; the 108 cells of §6, their JSONs and their generated sets are not touched at any point (a test pins the first 108 ids of `build_matrix()` to their Phase 6 values).

1. Shared foundation, no training. (a) `config.py`: the Phase 8 dataclasses, `TrainConfig.grad_clip` accepting `None`, the knob grids, the smoke sizes; `training.py` skips clipping when `grad_clip` is `None`. (b) `matrix.py`: the grammar of §4.8, `Cell` with `knob` and `knob_value` (keyword fields; the positional `Cell(model, sampler, steps, w, train_seed)` and `cell.w` keep working for the diffusion cells), one-shot NFE, the variant table, `build_matrix()` extended by the five Phase 8 families in the order of §6 (147 cells) and `build_ablation_matrix()` (43 cells). (c) `eval/report.py` and `utils.py`: the two new keys, `metadata.seeds.fit`, the unconditional rule of §4.7 item 3, the `results/phase8/` directories. (d) `baselines/samplers.py` and `baselines/density.py` with their tests. (e) `registry.py` and the scripts that consult it (`train.py`, `evaluate.py` with `--ablation`, `run_matrix.py` with `--ablation`, `figures.py`, `model_report.py`, `sample.py`), with the four diffusion models and `ae_prior_latent` registered and no behavioural change for the former. (f) `aggregate.py` and `figures.py` read the knob from `cell_id`, F6 iterates the diffusion models only, the main table gains the E and F rows (empty until 8.4), `index.html` gains the new groups; `aggregate.py` is run and the regenerated tables and README blocks are committed with it. (g) The three C-link cells are evaluated through `run_matrix.py --run --filter 'ae_prior_latent-*'` as the acceptance run of the one-shot path. Tests: the frozen 108 ids; knob round trips including `psiinf`; the counts 147 and 43; the truncated normal's bounds, pairing, monotonicity in ψ and its ψ = ∞ limit; `unit_to_signed` and a `clip_fraction` of 0 through `generate_set`; EM on a synthetic mixture; the registry covering every model name and every spec's samplers; the existing smoke tests unchanged.
2. Setting E. `nn/vae.py`, `baselines/vae.py`, `scripts/train_vae.py`, the registry entries of `cvae_bern_pixel` and its variants, the smoke test of the VAE path, a resume test. Tests with known answers: log C continuous at the series boundary and equal to the closed form; ∫₀¹ p(x | λ) dx = 1 by quadrature; log p_CB − log p_Bern = log C(λ); C(λ) ≥ 2 with equality only at 1/2; the analytic KL against a Monte-Carlo estimate; the ELBO of a decoder that outputs λ = 1/2 everywhere equals −784 log 2 − KL; on a one-dimensional linear-Gaussian model with an analytic log p(x), L₁ ≤ L₁₀ ≤ L₁₀₀ ≤ log p(x) and L₁ = log p(x) when q is the true posterior. Then train `train_seed ∈ {0, 1, 2}` and run `--likelihood` on the three (IWAE in chunks of 50 images × 100 samples with the class loop outside).
   Gate G-E, each clause on the CHANGELOG with its numbers: (i) the IWAE-1000 class-marginal NLL of `cvae_bern_pixel` on the dynamically binarised test set is at most 95 nats and lies at least 0.5 nat below its ELBO (an implementation error lands far away: an independent-pixel model is near 205 nats, a decoder that ignores z near 150; 90 nats is reported as a soft target, since the reference value of Burda et al. is a 50-d latent trained for 3,280 epochs); (ii) the judge's accuracy on posterior-mean reconstructions of the real test set is at least 0.99 for all three seeds, and at least 8 of the 20 latent units are active (Var_x[μ_j(x, y)] > 0.01, Burda et al. 2016 §5.2), the second clause because in the M2 form the label reaches the decoder directly and the first clause alone would pass for a decoder that ignores z; (iii) TRTS of the `prior` cells at τ = 1 is at least 0.95 for all three seeds; per-class coverage is reported, not gated, because it is one of the results of the phase. A failed clause stops the phase and waits for the author.
3. Setting F. `nn/gan.py`, `baselines/gan.py`, `training_gan.py`, `scripts/train_gan.py`, the registry entries of `cgan_sn_pixel` and its variants, the smoke test of the GAN path (4 generator updates on the fixture), a resume test that includes dropout so the saved RNG state is exercised, a test that the probe and the snapshot leave the trajectory unchanged, a test that standing statistics change the buffers and leave them finite. Tests with known answers: σ(W̄) within 1 % of `torch.linalg.matrix_norm(ord=2)` after the power iterations and u unchanged in eval mode; conditional BatchNorm with all-equal labels equals affine BatchNorm and a class's gain does not change another class's output; the hinge discriminator loss is 0 with zero gradient at D(real) = 5, D(fake) = −5 and 2 at 0/0; the non-saturating loss at D = 0 is 2 log 2; R1 of a linear discriminator equals (γ/2)‖w‖²; the orthogonal term of an orthogonal matrix is 0; maxout equals the maximum over its pieces; a generator step changes only generator parameters. Then train `train_seed ∈ {0, 1, 2}`.
   Gate G-F for every seed: (i) TRTS of the ψ = ∞ cell at least 0.98; (ii) per-class coverage at least 0.5 (the mode-dropping detector); (iii) no drift over the last 10 epochs of `fd_curve`: B = |mean(last 5) − mean(first 5)| / mean(last 10) at most max(0.10, 1.5 × q95_B), where q95_B is the 95th percentile of the same statistic under the probe's own null, `results/reference/probe_null.json` (`reference.py --probe-null`: the real test set stays the reference and 200 sequences of 10 independent 2,000-image subsets of the real training set play the epochs, so the null is the noise of a perfect generator on this probe; whenever 1.5 × q95_B exceeds 0.10 the null threshold decides and the CHANGELOG says so). The statistic that decided until 2026-09-14, A = (max − min) / mean of the same window, and its null q95 are recorded next to B as information and decide nothing: a converged probe sits on its own finite-sample floor (`fd_floor` at n = 2,000 in `metric_sanity.json`; the 1/N bias of Chong & Forsyth 2020), where A measures sampling jitter and grows as the model improves, so the old rule penalised the better seed. The summary fields are those of §4.5 (`fd_stability`, `probe_fd_floor`, `probe_fd_last10_mean`, `probe_uses_ema`); `train_gan.py --gate` recomputes them from the stored curve. A failed seed sends the agent to the F-sn and F-ndis ablations first; no constant is changed without the author.
4. F0: the 2014 networks and recipe of §4.4/§4.5, the registry entry, three seeds, no gate.
5. The main matrix: `run_matrix.py --dry-run` (ETA into the CHANGELOG, §2.4 item 2, even though the projection is far below the cost gate), `--run` for the 36 remaining cells, `figures.py`, `aggregate.py`. Acceptance: `--missing` prints nothing for the 147 cells.
6. Ablations: train the 21 remaining variant networks by name with `train_vae.py`/`train_gan.py` (`cgan_sn_pixel_noema` for three seeds, the others for seed 0), then `run_matrix.py --ablation --dry-run` and `--ablation --run`; the 43 JSONs land under `results/phase8/ablation/cells/`.
7. Consolidation: the tables and figures of §4.10 (equivalent w, ablation, VAE likelihood, F9, F10), `reproduce.sh` with the stages `baselines` (after `train`) and `ablation` (after `matrix`), README, the `audit` line with cells, seeds, GPU-hours and the number of tests.

Acceptance: `uv run pytest` green including the smoke tests; 147 + 43 cell JSONs valid; both gates recorded with their numbers; one `aggregate.py` call regenerates every table and F figure from `results/` alone and one `figures.py` call every V figure; `reproduce.sh --dry-run` lists nine stages with ETAs; every item of §9 holds.

Stop: post the main table, F9, F10, the equivalent-w table, the gate evidence and every decision taken where the plan was silent; ask "Phase 8 (historical baselines) is complete." There is no next phase.

## 6. Experiment matrix (protocol constant)

| Family | Model | Sampler / steps | w | Training seeds | Cells |
|---|---|---|---|---|---|
| Baseline | `ddpm_unet_pixel` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis A | `ddpm_unet_pixel` | ddim 50 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis A, steps | `ddpm_unet_pixel` | ddim 10, 20, 100 | `w_main` | 0, 1, 2 | 9 |
| Axis B | `fm_unet_pixel` | euler 50 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis B, steps | `fm_unet_pixel` | euler 10, 20, 100 | `w_main` | 0, 1, 2 | 9 |
| Axis C | `ddpm_unet_latent` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |
| Axis D | `ddpm_dit_pixel` | ancestral 1000 | `w_grid` (6) | 0, 1, 2 | 18 |
| E (Phase 8) | `cvae_bern_pixel` | prior 1 | `tau_grid` (5) | 0, 1, 2 | 15 |
| E, GMM prior (Phase 8) | `cvae_bern_pixel` | gmm 1 | `tau_main` (placeholder) | 0, 1, 2 | 3 |
| F (Phase 8) | `cgan_sn_pixel` | direct 1 | `psi_grid` (5) | 0, 1, 2 | 15 |
| F0 (Phase 8) | `cgan_mlp2014_pixel` | direct 1 | `psi_main` | 0, 1, 2 | 3 |
| C-link (Phase 8) | `ae_prior_latent` | prior 1, gauss 1, gmm 1 | `tau_main` | 0 | 3 |

108 cells before Phase 8 and 147 after it, each one 10,000-image generated set plus the full evaluation; the Phase 8 families are appended after the seven above in this order, so the first 108 positions of `build_matrix()` never change. Trained networks: 12 diffusion networks, 1 autoencoder (`ae_s0`, shared by all three axis C seeds and by C-link per §4.8), 1 judge; Phase 8 adds 3 VAEs, 3 GANs and 3 MLP GANs.

Ablation cells of Phase 8 (47; `results/phase8/ablation/`; excluded from the main table, F1–F10 and the equivalent-w table; each variant changes exactly one setting of its base):

| Group | Variant models (base + suffix) | Cells |
|---|---|---|
| E-dz | `cvae_bern_pixel_dz2`, `_dz10`, `_dz50`, `_dz200` (d_z) | prior at `tau_main` and `ablation_tau`, seed 0: 8 |
| E-beta | `cvae_bern_pixel_beta025`, `_beta05`, `_beta2`, `_beta4` (β) | 8 |
| E-lik | `cvae_cb_pixel` (continuous Bernoulli on the grey intensities, the main setting until 2026-09-14), `cvae_bern_pixel_cbdeq` (CB on dequantised data), `cvae_bern_pixel_cbwarp` (CB on warped data, γ = 0.1), `cvae_bern_pixel_sigma` (Gaussian with one learned σ) | prior and gmm at `tau_main`, seed 0: 8 |
| E-gate | `cvae_bern_pixel` with `gauss` (K = 1, full covariance) and `cvae_bern_pixel_gmm30` (`gmm` with K = 30; no training, the base checkpoint) at `tau_main`, seed 0 | 2 |
| F-ema | `cgan_sn_pixel_noema`, seeds 0, 1, 2 (the claim is about spread) | direct at `psi_main` and `ablation_psi`: 6 |
| F-sn | `cgan_sn_pixel_nosn` (hinge kept), `cgan_sn_pixel_nosnns` (no SN, non-saturating loss) | 4 |
| F-ndis | `cgan_sn_pixel_ndis1`, `cgan_sn_pixel_ndis5` | 4 |
| F-cond | `cgan_sn_pixel_concat` | 2 |
| F-orth | `cgan_sn_pixel_orth` | 2 |
| F-r1 | `cgan_mlp2014_pixel_r1`, `cgan_mlp2014_pixel_adam`, `cgan_mlp2014_pixel_minimax` | direct at `psi_main`, seed 0: 3 |

Variant networks: 24 (F-ema has three seeds, the others one; `cvae_cb_pixel` already exists with three seeds from the time it was the main model of E, the other 21 are trained in task 6).

Cost, measured in the dry run: cell seconds ≈ (10,000 / generation batch) × steps × (2 if w ≠ 1 else 1) × t_fwd(batch) + t_eval, with t_eval about one to two minutes on the RTX 5070. The U-Net forward is about 2.7 GFLOPs per image, so the ancestral cells of the pixel U-Net and of DiT dominate (tens of minutes each); latent cells are far cheaper; DDIM and Euler cells take a minute or two. Expect one to two days of GPU time for the whole matrix. Training: 12 networks at the shared budget, roughly 10–20 minutes each for the U-Net, comparable or somewhat more for DiT.

## 7. Paper to implementation map

| Paper | Contribution here | Where |
|---|---|---|
| Auto-Encoding Variational Bayes | KL-regularised latent, reparameterisation; Phase 8: the VAE itself, its ELBO and the analytic KL | `nn/autoencoder.py`; `nn/vae.py`, `baselines/vae.py` (setting E) |
| Semi-supervised Learning with Deep Generative Models (M2) | Class-conditional VAE: p(y) p(z) p(x | y, z), q(z | x, y) | `nn/vae.py` |
| The continuous Bernoulli | A coherent likelihood for [0, 1] pixels; log C(λ) | `baselines/vae.py` |
| Importance Weighted Autoencoders | The IWAE estimator of log p(x), used for the reference likelihood | `baselines/vae.py` |
| From Variational to Deterministic Autoencoders | Ex-post density estimation: per-class GMM on posterior means | `baselines/density.py` (`gmm`, `gauss`) |
| Generative Adversarial Nets; Conditional GAN | Phase 8: the 2014 MLP conditional GAN, the non-saturating loss, maxout | `nn/gan.py`, `baselines/gan.py` (F0) |
| DCGAN | Architecture guidelines and the training recipe of setting F | `nn/gan.py` |
| Spectral Normalization for GANs; cGANs with Projection Discriminator | Spectral normalisation by power iteration, the hinge loss, projection conditioning, conditional BatchNorm | `nn/gan.py`, `baselines/gan.py` |
| Large Scale GAN Training (BigGAN) | The truncation trick as the GAN's knob; orthogonal regularisation; standing statistics | `baselines/samplers.py`, `baselines/gan.py`, `training_gan.py` |
| The Unusual Effectiveness of Averaging in GAN Training | Generator EMA | `training_gan.py` |
| Which Training Methods for GANs do actually Converge? | The R1 penalty of the F0 ablation | `baselines/gan.py` |
| Deep Unsupervised Learning using Nonequilibrium Thermodynamics | Forward and reverse Markov chains | `diffusion/schedule.py` |
| U-Net | Encoder–decoder with skip connections | `nn/unet.py`, `nn/blocks.py` |
| Denoising Diffusion Probabilistic Models | ε-prediction, linear schedule, ancestral sampling | `diffusion/ddpm.py`, baseline |
| Denoising Diffusion Implicit Models | Deterministic sampler, fewer steps | `diffusion/ddim.py` (axis A) |
| Classifier-Free Diffusion Guidance | Label dropping, guided combination, w sweep | `diffusion/cfg.py`, `training.py` |
| High-Resolution Image Synthesis with Latent Diffusion Models | Two stages, scale factor | `nn/autoencoder.py`, `diffusion/latent.py` (axis C) |
| Flow Matching for Generative Modeling | Linear path, velocity regression, ODE sampling | `diffusion/flow.py` (axis B) |
| Scalable Diffusion Models with Transformers | Patchify, adaLN-Zero, FLOPs as scale | `nn/dit.py`, `eval/efficiency.py` (axis D) |
| How good is my GAN? | TSTR and TRTS | `eval/classifier_metrics.py` |
| Reliable Fidelity and Diversity Metrics for Generative Models | Density and coverage | `eval/feature_metrics.py` |
| The Role of ImageNet Classes in Fréchet Inception Distance | Feature-space bias; MNIST-trained encoder and the caption caveat | `eval/feature_metrics.py` |
| Exposing flaws of generative model evaluation metrics and their unfair treatment of diffusion models | Extractor choice; memorisation check | `eval/memorization.py` |

## 8. Out of scope (not built without the author's approval)

- Any two-variable combination (DiT in latent space, Flow Matching with DiT, the SD3-like integration).
- VAE and GAN beyond the settings E, F, F0 and C-link of Phase 8: the 2013 MLP VAE replication (E0), Stacked-MNIST mode counting, birthday-paradox support estimation, Parzen-window likelihoods, a multi-judge robustness column, larger or ResNet GANs; learned variance; other noise schedules; higher-order ODE solvers; DDIM with η > 0 in the protocol (the parameter exists for the identity test only).
- Perceptual or adversarial autoencoder losses; VQ latents.
- Inception FID, DINO or CLIP features, any pretrained network; other datasets or resolutions.
- Per-model hyper-parameter tuning; mixed-precision training or sampling.
- Metrics, figures, scripts or documents beyond those named in §3.2, §4.7, §4.10 and §5.
- Publication: no remote, licence or release until the author asks.

## 9. Definition of done

1. Five implementations exist and are exercised by the tests and the matrix: the baseline DDPM and axes A, B, C, D, each changing exactly one variable relative to its comparison target.
2. The shared modules are used by all models: one guidance implementation, one training loop, one evaluation entry point.
3. The evaluation implements TSTR with the real ceiling, TRTS, FD and PRDC in an independently trained feature space, the memorisation check, and efficiency (parameters, FLOPs, training time, generation time); every metric has a test with a known expected outcome.
4. All 108 cells of §6 have JSON results with complete metadata; the main table reports mean ± std over three seeds at the same training budget and guidance weight; the catalogue of §4.10 is complete.
5. Every number in the README, the tables and the figures traces to a JSON under `results/`, and one `aggregate.py` call regenerates every table, every F figure and `figures/index.html` from `results/` alone; every image in a V figure traces to a stored generated set, or to a checkpoint plus the figure seed recorded in `figures_log.json`, and one `figures.py` call regenerates them. Every link in `index.html` resolves; tracked PNG under `figures/` stays below 40 MB and a full V-series regeneration below 15 GPU-minutes.
6. `reproduce.sh` reproduces everything from a fresh local clone; `pytest` including the smoke test passes on CPU.
7. The repository follows §2 and contains nothing from §8.
8. Phase 8: settings E and F exist with three seeds each and are scored by the unchanged pipeline; the 39 Phase 8 cells of §6 and the 47 ablation cells have JSON results with complete metadata; gates G-E and G-F are recorded with their numbers; the main table carries the E and F rows, and the equivalent-w, ablation and VAE-likelihood tables and F9/F10 regenerate from `results/` alone; `reproduce.sh --dry-run` lists the `baselines` and `ablation` stages.
