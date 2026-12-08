# okls-kernel: fast Online KL-Shampoo directions in JAX

`okls_kernel` computes the update direction of **Online KL-Shampoo (OKLS)** for many matrices at once on one or
several GPUs, for example the expert banks of a mixture-of-experts transformer. It depends only on JAX and optax.
License: Apache-2.0 (see `LICENSE`).

On 8×H100, in a 6-layer mixture-of-experts language model, the recommended settings run the whole training step at
1.037× the time of a tuned Muon baseline. At equal wall-clock time, OKLS reaches a lower held-out loss than that
baseline (see Results).

## Credits and provenance

This is an independent implementation, written from the published equations:
- **Online KL-Shampoo**, by Tilde Research: the online KL-Shampoo update, its warm start and its default
  hyperparameters (β1 = 0.9684, β2 = 0.9482, ε = 1e-9). Reference release:
  github.com/tilde-research/online-kl-shampoo-release.
- **KL-Shampoo**, the Kullback–Leibler view of Shampoo's Kronecker factors (arXiv:2509.03378).
- **CANS**, Chebyshev-accelerated Newton–Schulz (arXiv:2506.10935): the idea of per-step polynomials for the coupled
  inverse-root iteration. This package's schedules are its own: greedy minimax schedules for a given eigenvalue range.
- **DASH** (arXiv:2602.02016): batching same-shape preconditioner blocks into one batched solve, and scaling by an
  upper bound on the largest eigenvalue.
- The eigenvalue bound combines the Wolkowicz–Styan bound (1980) with the Collatz–Wielandt bound of |S|.

No code from the reference release was copied; that release carries no license. The float64 test reference is
written from the update equations below.

## Install

```bash
pip install -e .            # jax and optax
pip install -e ".[test]"    # plus pytest, pytest-timeout
```

## Quick start

```python
import optax
from okls_kernel import okls_directions

directions = okls_directions(
    beta1=0.9684, beta2=0.9482, eps=0.0,           # OKLS
    eps_rel=0.03, warm_ridge=0.0,                   # stability (see "Stability options")
    mm="tf32", cans_delta=1e-4, refresh_every=3,    # speed (see "Recommended settings")
    norm="sphere",                                  # or "matrix": |D|_F = sqrt(n) per matrix
)
tx = optax.chain(directions, optax.scale(-learning_rate))   # or your own step on top of the directions
```

`okls_directions` is an optax `GradientTransformation`. It maps a pytree of 2D/3D/4D matrix leaves (gradients) to
OKLS directions of the same shapes, dtypes and shardings. It keeps its state (momentum, factors, inverse roots) in a
layout batched by shape and sharded like the work.

## Algorithm

Each weight matrix G (m × n) carries a momentum M, two Kronecker factors S_a (m × m) and S_b (n × n), and their
inverse square roots P_a and P_b. Each step does:

```
first nonzero gradient:  S_a = sqrt(m / (n |G|²)) G Gᵀ + (|S_a|_F / sqrt(m) + ε) I    (likewise S_b);  P = S^-1/2
M  <- β1 M + (1 - β1) G;    N = (1 - β1) G + β1 M                                      (Nesterov)
S_a <- β2 S_a + (1 - β2)/n (G P_b)(G P_b)ᵀ + ε I                                       (KL rule: previous roots)
S_b <- β2 S_b + (1 - β2)/m (P_a G)ᵀ(P_a G) + ε I
P_a, P_b <- S_a^-1/2, S_b^-1/2        (coupled Newton–Schulz iteration, below)
D = P_a N P_b
```

Each matrix warm-starts on its **first nonzero** gradient and returns D = 0 until then. A matrix whose first gradient
is exactly zero (an expert that received no tokens) would otherwise start from S = εI and produce non-finite roots.

**Inverse roots** (`cans.py`). The spectrum is scaled into (0, 1] by an upper bound L on the largest eigenvalue.
Then Y_0 = S / L, Z_0 = I, and each step k computes X_k = Z_k Y_k, Y_{k+1} = Y_k p_k(X_k), Z_{k+1} = p_k(X_k) Z_k
with p_k(x) = a_k + b_k x. Z_K / sqrt(L) is the root.
- Each schedule (`CANS_SCHEDULES[δ]`) picks every step's (a, b) to minimize max |1 − x p(x)²| over the interval the
  previous steps leave, starting from [δ, 1], until |x − 1| ≤ 1e-3.
  - That takes 5 steps for δ = 1e-2, 6 for 1e-3, 7 for 1e-4, 9 for 1e-5 and 10 for 1e-6 (the default).
  - Eigenvalues below δ·L do not converge. They get a floored root, which acts like a relative damping.
- The GEMMs run on fp16 copies with fp32 accumulation (each copy scaled to its step's spectral bound), or in TF32.

## What makes it fast

- **Shape buckets.** Every matrix of the same shape, across all leaves, goes into one `(rows, m, n)` batch.
  - Tall matrices are transposed to wide first. This is exact: OKLS is symmetric under G → Gᵀ with S_a and S_b
    swapped.
  - Each bucket needs one set of batched GEMMs, not one per leaf.
- **Work spread over the devices.**
  - Replicated buckets are padded to the device count and split over the mesh. Each device updates only its rows,
    and the directions are all-gathered back. A per-leaf implementation computes every root on every device.
  - Expert banks (4D leaves sharded on dim 1 over `expert_axis`) stay in their sharding. Each device updates its own
    experts, all same-shape banks in one `shard_map`.
  - `exclude_axes` names mesh axes the buckets should not be split over, for example a slow cross-host axis.
- **State in the bucket layout.** Momentum, factors and roots are stored sharded the way the work is, so no state
  moves between steps.
- **Two conds per update, whatever the bucket count.** The warm start and the `refresh_every` roots are
  data-dependent branches. On GPU each `lax.cond` makes the host read its predicate, which stalls the launch
  pipeline. So the transform puts one cond around all buckets.
- **No masking passes.** A matrix still waiting for its first gradient (or a padding row) stays exactly zero through
  the update.
- **Speed options** (all off by default):
  - `mm="tf32"` or `"bf16x3"`: the factor-update and direction GEMMs in TF32, or as three bf16 passes (about fp32
    accuracy).
  - `cans_delta=δ`: a shorter root schedule for eigenvalue ratios down to δ. `cans_gemm="tf32"` runs it with TF32
    GEMMs instead of scaled fp16 copies.
  - `refresh_every=k`: the roots are recomputed on every k-th update only; the factors still update every step. This
    changes the algorithm (roots up to k − 1 steps old).
- **Variant.** `post="ns"` applies Muon's Newton–Schulz to each OKLS direction (coefficients passed in).

## Stability options

These options fix a failure found in language-model training: the absolute ε and the warm start's ridge overwhelm the
factors as the gradients shrink.
- Under the KL rule the factors scale like |G| (S_a ~ G S_b⁻¹ Gᵀ / n). The gradient shrinks 20–100× in the first few
  hundred steps.
- So any isotropic term fixed in absolute units ends up as most of each factor: the absolute ε, which accumulates to
  ε/(1−β2), or the warm start's ridge at a slow β2.
- The preconditioner then goes to a multiple of I, and OKLS becomes normalized momentum.

Short diagnostic runs (the model below, 800 of 3030 steps, 4×GB200):

| setting | ε/(1−β2) share of the mean eigenvalue | median condition number | train loss, mean over steps 600–799 |
|---|---|---|---|
| ε 1e-9 (default) | 0.025 | 10^3.3 | 2.547 |
| ε 1e-7 | 0.97 | ~1 | 2.722 |
| ε 1e-5 | 1.00 | ~1 | 3.638 |
| β2 .98 | 0.71 | 10^0.6 | 2.868 |
| `eps=0, eps_rel=0.03` | — | 10^2.6 | 2.544 |
| `eps=0, eps_rel=0.03`, β2 .98 | — | 10^2.3 | 2.762 |
| `eps=0, eps_rel=0.03, warm_ridge=0` | — | 10^2.6 | **2.509** |
| `eps=0, eps_rel=0.03, warm_ridge=0`, β2 .98 | — | 10^2.5 | **2.514** |

With `eps=0, eps_rel=0.03, warm_ridge=0` both failure modes are gone. These settings also precondition from the first
step: median condition number 10^3 at step 50, against 10^1.2 with the defaults.

The options:
- `eps_rel` takes every inverse root of S + eps_rel·(tr S / d)·I, a ridge relative to the factor's own mean
  eigenvalue.
  - With `eps=0` the directions are invariant to the gradient scale.
  - Every damped factor's condition number is at most 1 + (λmax/mean)/eps_rel.
  - It turns `balance` on. Without an absolute ε nothing pins the S_a/S_b gauge: at β2 .98 the pair drifted 1.5
    decades apart per 200 steps.
- `balance=True` rescales each pair to equal mean eigenvalues after every update. D and the factor updates are
  exactly invariant under S_a → S_a/c, S_b → c·S_b, so at ε = 0 (or with `eps_rel`) it changes no direction.
- `warm_ridge` scales the warm start's isotropic term, warm_ridge·|S_0|_F/√d·I. It defaults to 1; 0 requires
  `eps_rel`.

## Recommended settings

```python
okls_directions(..., eps=0.0, eps_rel=0.03, warm_ridge=0.0,   # stability
                mm="tf32", cans_delta=1e-4, refresh_every=3)  # speed
```

## Results

**Setup.**
- **Model:** a 6-layer mixture-of-experts language model of width 512 (2 MLA and 4 KDA attention layers, 384 experts
  of 256 × 384 per layer).
- **Baseline:** a tuned Muon recipe. Its hidden matrices take a Newton–Schulz direction inside a fixed-norm
  ("sphere") step, with Adam on the other parameters.
- **OKLS:** replaces the Newton–Schulz direction with the OKLS direction (`norm="sphere"`). Everything else stays the
  same: the step on the sphere, the learning-rate schedule and the Adam side.
- **Loss:** held-out loss is the Paloma macro average.
- **Seeds:** one seed per configuration. Same-seed runs see the same batches. The run-to-run noise of a single Paloma
  number is about ±0.003.

**Optimizer update time** (the whole optimizer update on the model's parameter tree with random gradients, after
warm-up):

| optimizer update | 8×H100 | 4×GB200 |
|---|---|---|
| Muon baseline (reference) | 30.9 ms | 31.2 ms |
| OKLS, per-leaf baseline (one leaf at a time, every root on every device) | 107.2 ms | 105.1 ms |
| OKLS, this package (fp32 GEMMs, 10-step roots) | 63.9 ms | 60.5 ms |
| + bf16x3 | 61.0 ms | 58.8 ms |
| + TF32 GEMMs, 7-step roots (δ 1e-4) | 47.5 ms | 45.9 ms |
| + roots every 2nd update (mean per update) | ≈41 ms | 41.4 ms |
| + roots every 3rd update (recommended) | see the full step below | 38.9 ms |

The per-update cost with `refresh_every=k` is taken over windows of k calls (the median of the windows' means). The
rows come from several benchmark runs (see Reproducibility).

**Full training runs** (3030 steps, seed 408, 8×H100). Step time is the whole training step, relative to the
Muon baseline's 0.1928 s:

| run | Paloma | step time |
|---|---|---|
| Muon baseline | 3.0227 | ×1 |
| OKLS, release defaults (ε 1e-9, warm ridge 1), bf16x3 | 3.0193 | ×1.142 |
| OKLS, stable settings, bf16x3 | 3.0027 | ×1.131 |
| OKLS, stable, TF32, 7-step roots | 3.0058 | ×1.097 |
| OKLS, stable, TF32, 7-step roots, roots every 2nd update | 3.0035 | ×1.058 |
| OKLS, stable, TF32, 6-step roots (δ 1e-3), roots every 2nd update | 3.0035 | ×1.050 |
| **OKLS, recommended settings** (roots every 3rd update) | **3.0034** | **×1.037** |

The speed settings change Paloma by +0.0007 to +0.0031 relative to the stable bf16x3 run, about the run-to-run
noise.

**Equal wall-clock time.** Each OKLS run gets the baseline's steps divided by its step-time ratio:

| model | steps (baseline / OKLS) | Paloma, Muon baseline | Paloma, OKLS | Δ | train-loss gap, last 20% |
|---|---|---|---|---|---|
| 3030-step run, s408 (roots every 2nd update) | 3030 / 2864 | 3.0227 | 3.0120 | −0.0107 | −0.0046 ± 0.004 |
| 10767-step run, s8 (recommended settings) | 10767 / 10383 | 2.8479 | 2.8426 | −0.0053 | +0.0025 ± 0.002 |

- In the longer run OKLS trails the baseline on training loss through most of the run and catches up only in the
  final learning-rate decay. Its held-out loss ends lower, but its training loss over the last 20% is slightly
  higher.
- The train-loss gaps at equal time pair different steps, so they carry batch noise (the ± is its standard error).

![Train loss of OKLS and the Muon baseline at equal wall-clock time](docs/okls-equal-time.png)

Train loss at equal wall-clock time (top) and the gap between the two runs at the same fraction of the budget
(bottom; below zero means OKLS is ahead). Curves are centred moving averages over 2% of the run; the legends give the
final Paloma. `scripts/plot_equal_time.py` redraws this figure from the public W&B runs. Both baseline runs were
restarted from step 0 after an outage, so their curves hold a first attempt (same configuration and seed) up to
about step 1,900–2,400 and the finishing attempt after; the final learning-rate decay and the final Paloma are the
finishing attempt's.

## Tests

```bash
pytest -q tests          # CPU; no model training
```

The tests cover:
- the bucket plan;
- agreement with a float64 reference of the equations above over a trajectory (1e-4 with exact roots; the fp16
  iteration's accuracy with CANS);
- 4-device sharded parity against unsharded;
- a zero first gradient;
- the refresh schedule;
- bf16x3 and TF32;
- the schedules' convergence;
- the eigenvalue bound;
- the stability options, including a regression test of the slow mode;
- agreement between the benchmark's two modes.

The fp16 root has 1–2% relative error at 6–10 dimensions and 0.15–0.3% at 256–512.

## Benchmark

```bash
python -m okls_kernel.bench --shapes d512 --iters 20                  # the model above, every local GPU
python -m okls_kernel.bench --shapes 2x384x256x384,30@512x512         # count@shape; 4D = expert bank
```

This times `per_leaf` against `bucketed` (this package) on the matrix leaves alone. The update times above come from
the full optimizer update in the training harness.

## Reproducibility

W&B runs of the training runs above (project `marin-community/belay-wn`, public):

| result | W&B run |
|---|---|
| Muon baseline, 3030 steps, s408 | [r14007](https://wandb.ai/marin-community/belay-wn/runs/bs-r14007-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| Muon baseline, 10767 steps, s8 | [r14006](https://wandb.ai/marin-community/belay-wn/runs/bs-r14006-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-tair-a220b6c3-copy) |
| OKLS release defaults, bf16x3 | [r14085](https://wandb.ai/marin-community/belay-wn/runs/bs-r14085-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| OKLS stable, bf16x3 | [r14293](https://wandb.ai/marin-community/belay-wn/runs/bs-r14293-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| OKLS stable, TF32, 7-step roots | [r14338](https://wandb.ai/marin-community/belay-wn/runs/bs-r14338-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207102547) |
| + roots every 2nd update | [r14339](https://wandb.ai/marin-community/belay-wn/runs/bs-r14339-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207105300) |
| 6-step roots, roots every 2nd update | [r14357](https://wandb.ai/marin-community/belay-wn/runs/bs-r14357-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207135221) |
| recommended (roots every 3rd update) | [r14358](https://wandb.ai/marin-community/belay-wn/runs/bs-r14358-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207141210) |
| equal time, 3030-step setting | [r14365](https://wandb.ai/marin-community/belay-wn/runs/bs-r14365-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207143153) |
| equal time, 10767-step setting | [r14373](https://wandb.ai/marin-community/belay-wn/runs/bs-r14373-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-ta-1207154253) |

Other runs: stability diagnostics okls-diag4 to okls-diag7 (GB200, 800 steps); update-time benchmarks r14053 and
r14238 (H100), r14100, r14233 and r14382 (GB200).
