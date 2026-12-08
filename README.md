# okls-kernel

Fast Online KL-Shampoo (OKLS) for JAX.

## In short

- OKLS is an optimizer. This package computes its update direction for many weight matrices at once.
- It runs on one GPU or on many GPUs.
- It needs only two libraries: JAX and optax.
- With the recommended settings, a training step takes 3.7% longer than with a tuned Muon optimizer.
- Given the same training time, OKLS reaches a lower held-out loss than Muon (see [Results](#results)).
- This is an independent implementation, written from the published equations (see [Credits](#credits)).

## Contents

1. [Results](#results)
2. [Install](#install)
3. [Quick start](#quick-start)
4. [Recommended settings](#recommended-settings)
5. [Why it is fast](#why-it-is-fast)
6. [Stability options](#stability-options)
7. [The algorithm](#the-algorithm)
8. [Tests](#tests)
9. [Benchmark](#benchmark)
10. [Reproducibility](#reproducibility)
11. [Credits](#credits)
12. [License](#license)

## Results

### The main result

We gave OKLS and Muon the same wall-clock time.
OKLS takes a little longer per step, so it gets fewer steps.

Held-out loss is the Paloma macro average. Lower is better.

| Time budget | Muon: steps | OKLS: steps | Muon: loss | OKLS: loss | Change |
|---|---|---|---|---|---|
| Short run | 3,030 | 2,864 | 3.0227 | 3.0120 | −0.0107 |
| Long run | 10,767 | 10,383 | 2.8479 | 2.8426 | −0.0053 |

OKLS ends lower in both runs.

The short run used roots every 2nd update. The long run used the recommended settings.

![Train loss of OKLS and Muon at the same wall-clock time](docs/okls-equal-time.png)

How to read the figure:

- Top row: training loss. Gray is Muon. Blue is OKLS.
- Bottom row: OKLS loss minus Muon loss, at the same point of the time budget. Below zero means OKLS is ahead.
- Curves are smoothed over 2% of the run.
- What it shows: OKLS trails on training loss for most of the run. It catches up in the final learning-rate decay.
- To redraw it: `python scripts/plot_equal_time.py docs/okls-equal-time`. It reads the public W&B runs.

### The setup

- Model: a language model with 6 layers and width 512.
  - It has 2 MLA attention layers and 4 KDA attention layers.
  - Each layer has 384 experts. Each expert matrix is 256 × 384.
- Muon baseline: a tuned Muon recipe.
  - Hidden matrices get a Newton–Schulz direction, taken as a fixed-size ("sphere") step.
  - All other parameters use Adam.
- OKLS: the same recipe, with one change.
  - The Newton–Schulz direction is replaced by the OKLS direction.
  - Everything else stays the same: the sphere step, the learning-rate schedule and Adam.
- Hardware: 8 H100 GPUs.
- Seeds: one seed per setting. Runs with the same seed see the same data in the same order.
- Noise: two runs of the same setting differ by about 0.003 in loss.

### Speed of the optimizer update

This times the optimizer update alone, after warm-up.
Lower is better.

| Version | 8 × H100 | 4 × GB200 |
|---|---|---|
| Muon (for reference) | 30.9 ms | 31.2 ms |
| OKLS, one parameter at a time (simple version) | 107.2 ms | 105.1 ms |
| OKLS, this package | 63.9 ms | 60.5 ms |
| + bf16x3 matrix products | 61.0 ms | 58.8 ms |
| + TF32 matrix products, 7-step roots | 47.5 ms | 45.9 ms |
| + roots every 2nd update | — | 41.4 ms |
| + roots every 3rd update (recommended) | — | 38.9 ms |

Each "+" row changes one thing from the row above.
A dash (—) means not measured on H100.
With roots every k-th update, the time is the average over k updates.

### Full training runs

All runs: 3,030 steps, seed 408, 8 × H100.
Step time is the whole training step. Muon's step takes 0.1928 seconds.

| Setting | Loss | Step time vs Muon |
|---|---|---|
| Muon | 3.0227 | 1.000 × |
| OKLS, original defaults, bf16x3 | 3.0193 | 1.142 × |
| OKLS, stable settings, bf16x3 | 3.0027 | 1.131 × |
| OKLS, stable, TF32, 7-step roots | 3.0058 | 1.097 × |
| + roots every 2nd update | 3.0035 | 1.058 × |
| + 6-step roots instead of 7 | 3.0035 | 1.050 × |
| OKLS, recommended settings | 3.0034 | 1.037 × |

- The speed options change the loss by 0.0007 to 0.0031. That is about the size of the noise.
- "Stable settings" are explained in [Stability options](#stability-options).

![Final loss against step time for each setting](docs/okls-speed-loss.png)

- Each dot is one row of the table. Gray is Muon. Orange is the recommended OKLS setting.
- Down is better loss. Left is faster.
- The dashed line is Muon's loss. Every OKLS setting is below it.
- To redraw it: `python scripts/plot_speed_loss.py docs/okls-speed-loss`.

## Install

```bash
pip install -e .            # installs jax and optax
pip install -e ".[test]"    # also installs pytest and pytest-timeout
```

## Quick start

```python
import optax
from okls_kernel import okls_directions

directions = okls_directions(
    beta1=0.9684, beta2=0.9482, eps=0.0,           # OKLS
    eps_rel=0.03, warm_ridge=0.0,                   # stability
    mm="tf32", cans_delta=1e-4, refresh_every=3,    # speed
    norm="sphere",                                  # or "matrix"
)
tx = optax.chain(directions, optax.scale(-learning_rate))
```

What `okls_directions` does:

- It is an optax `GradientTransformation`.
- Input: a pytree of gradients. Each leaf is a 2D, 3D or 4D array of matrices.
- Output: the OKLS directions, with the same shapes, dtypes and shardings.
- It keeps its own state: momentum, factors and inverse roots.
- You can add your own step on top of the directions instead of `optax.scale`.
- `norm="matrix"` scales each direction D to a Frobenius norm of sqrt(n).

## Recommended settings

```python
okls_directions(..., eps=0.0, eps_rel=0.03, warm_ridge=0.0,   # stability
                mm="tf32", cans_delta=1e-4, refresh_every=3)  # speed
```

## Why it is fast

### Same-shape matrices are done together

- All matrices with the same shape go into one batch, called a bucket.
- Each bucket needs one set of batched matrix products. A simple version needs one set per matrix.
- Tall matrices are turned on their side (transposed) first. This changes nothing in the result.

### The work is split over the GPUs

- Each GPU updates only its share of each bucket. The results are then shared with every GPU.
- A simple version computes every matrix on every GPU.
- Expert matrices that are already split over GPUs stay where they are. Each GPU updates its own experts.
- `exclude_axes` lists device axes the work should not be split over. Example: a slow link between hosts.

### Nothing moves between steps

- The optimizer state is stored in the same layout as the work.

### Few pauses on the GPU

- Some choices depend on the data. Example: "is this the first nonzero gradient?"
- On GPU, each such choice (`lax.cond`) makes the host wait.
- This package makes only two such choices per update, however many buckets there are.

### No extra masking

- A matrix that has not yet seen a nonzero gradient stays exactly zero. So is a padding row.
- No extra pass is needed to mask them.

### Speed options

All are off by default.

| Option | What it does |
|---|---|
| `mm="tf32"` | Matrix products in TF32. |
| `mm="bf16x3"` | Matrix products as three bf16 passes. About as accurate as fp32. |
| `cans_delta=δ` | A shorter root computation. It handles eigenvalue ratios down to δ. |
| `cans_gemm="tf32"` | The root computation in TF32 instead of scaled fp16. |
| `refresh_every=k` | Roots are recomputed every k-th update only. Factors still update every step. This changes the algorithm a little: roots can be up to k − 1 steps old. |
| `post="ns"` | Applies Muon's Newton–Schulz to each OKLS direction. A variant. |

## Stability options

### The problem

In language-model training, the original settings can turn OKLS into plain normalized momentum.

1. The gradients shrink 20 to 100 times in the first few hundred steps.
2. The factors shrink with them.
3. Some terms do not shrink: the fixed ε, and the "ridge" added at the start.
4. These terms end up as most of each factor.
5. The preconditioner becomes a multiple of the identity. It no longer does anything useful.

### What we measured

Short runs: 800 of 3,030 steps, on 4 GB200 GPUs.

| Setting | Share of ε in the factor (0 = no ε) | Typical condition number | Train loss, steps 600–799 |
|---|---|---|---|
| ε 1e-9 (original default) | 0.025 | $10^{3.3}$ | 2.547 |
| ε 1e-7 | 0.97 | about 1 | 2.722 |
| ε 1e-5 | 1.00 | about 1 | 3.638 |
| β2 0.98 | 0.71 | $10^{0.6}$ | 2.868 |
| `eps=0, eps_rel=0.03` | 0 | $10^{2.6}$ | 2.544 |
| `eps=0, eps_rel=0.03`, β2 0.98 | 0 | $10^{2.3}$ | 2.762 |
| `eps=0, eps_rel=0.03, warm_ridge=0` | 0 | $10^{2.6}$ | 2.509 |
| `eps=0, eps_rel=0.03, warm_ridge=0`, β2 0.98 | 0 | $10^{2.5}$ | 2.514 |

- A condition number near 1 means the preconditioner does nothing.
- The last two rows fix both problems. They have the lowest loss.
- They also work from the first step. At step 50 the typical condition number is $10^{3}$, against $10^{1.2}$ with the original defaults.

### The options

`eps_rel`
- Adds a ridge that scales with the factor itself: eps_rel × (mean eigenvalue) × I.
- With `eps=0`, the directions no longer depend on the size of the gradient.
- It keeps every condition number at most 1 + (largest eigenvalue / mean eigenvalue) / eps_rel.
- It turns on `balance` (below).

`balance=True`
- Keeps the two factors of each matrix at the same mean size.
- Without it, the two factors can drift apart. At β2 0.98 they drifted 1.5 orders of magnitude apart every 200 steps.
- With `eps=0` or `eps_rel`, it never changes a direction. The direction does not depend on how size is split between the two factors.

`warm_ridge`
- Sets the size of the ridge added at the first step.
- Default: 1. Setting it to 0 requires `eps_rel`.

## The algorithm

This section is for readers who want the equations.

### Symbols

- $G$: the gradient of one weight matrix, of size $m \times n$.
- $M$: the momentum.
- $S_a$ ($m \times m$) and $S_b$ ($n \times n$): the two factors.
- $P_a$ and $P_b$: their inverse square roots.
- $D$: the output direction.
- $\beta_1$ and $\beta_2$: decay rates. $\varepsilon$: a small number.

### One step

Momentum, with Nesterov:

```math
M \leftarrow \beta_1 M + (1 - \beta_1) G, \qquad N = (1 - \beta_1) G + \beta_1 M
```

Factors. These use the roots from the previous step:

```math
S_a \leftarrow \beta_2 S_a + \frac{1 - \beta_2}{n} (G P_b)(G P_b)^\top + \varepsilon I
```

```math
S_b \leftarrow \beta_2 S_b + \frac{1 - \beta_2}{m} (P_a G)^\top (P_a G) + \varepsilon I
```

Roots (see [Inverse roots](#inverse-roots)) and the direction:

```math
P_a = S_a^{-1/2}, \qquad P_b = S_b^{-1/2}, \qquad D = P_a N P_b
```

### The first nonzero gradient

On its first nonzero gradient, each matrix starts its factors like this (and the same way for $S_b$):

```math
S_0 = \sqrt{\frac{m}{n \|G\|_F^2}} \, G G^\top, \qquad S_a = S_0 + \left( r \, \frac{\|S_0\|_F}{\sqrt{m}} + \varepsilon \right) I
```

- $r$ is `warm_ridge` (default 1).
- Until then, the matrix returns $D = 0$.
- Why: an expert can get no tokens, so its first gradient can be exactly zero.
- Starting from that zero gradient would give $S = \varepsilon I$ and roots that are not finite.

### Inverse roots

The code is in `cans.py`.

1. Find $L$, an upper bound on the largest eigenvalue of $S$.
2. Start with $Y = S / L$ and $Z = I$.
3. Repeat for each step $k$:

```math
X = Z Y, \qquad p_k(X) = a_k I + b_k X, \qquad Y \leftarrow Y \, p_k(X), \qquad Z \leftarrow p_k(X) \, Z
```

4. The root is $S^{-1/2} \approx Z / \sqrt{L}$.

How the steps are chosen:

- Each schedule `CANS_SCHEDULES[δ]` picks $a_k$ and $b_k$ for every step.
- Each step is as good as possible on the range left by the steps before it. The first range is $[\delta, 1]$.
- It stops when every eigenvalue is within 0.001 of 1.

| δ | Steps |
|---|---|
| 1e-2 | 5 |
| 1e-3 | 6 |
| 1e-4 | 7 |
| 1e-5 | 9 |
| 1e-6 (default) | 10 |

- Eigenvalues below $\delta L$ do not fully converge. Their root is capped, which acts like extra damping.
- The matrix products run on fp16 copies, added up in fp32. Or they run in TF32.

## Tests

```bash
pytest -q tests          # runs on CPU; does not train a model
```

The tests check:

- how matrices are grouped into buckets;
- agreement with a float64 version of the equations above, over many steps;
- that 4 devices give the same result as 1 device;
- a first gradient that is exactly zero;
- the root refresh schedule;
- the bf16x3 and TF32 options;
- that the root schedules converge;
- the eigenvalue bound;
- the stability options, including a test for the slow-down problem;
- that the two benchmark modes agree.

Accuracy of the fp16 root: 1–2% relative error for 6–10 dimensions, 0.15–0.3% for 256–512 dimensions.

## Benchmark

```bash
python -m okls_kernel.bench --shapes d512 --iters 20                  # the model above, on every local GPU
python -m okls_kernel.bench --shapes 2x384x256x384,30@512x512         # count@shape; 4D = expert bank
```

- This compares the simple version (`per_leaf`) with this package (`bucketed`).
- It times the matrix leaves alone.
- The update times in [Results](#results) come from the full optimizer update inside the training code.

## Reproducibility

All training runs are public on W&B, in the project `marin-community/belay-wn`.

| Run | Link |
|---|---|
| Muon, short run (3,030 steps, seed 408) | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14007-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| Muon, long run (10,767 steps, seed 8) | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14006-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-tair-a220b6c3-copy) |
| OKLS, original defaults, bf16x3 | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14085-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| OKLS, stable, bf16x3 | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14293-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58) |
| OKLS, stable, TF32, 7-step roots | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14338-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207102547) |
| + roots every 2nd update | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14339-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207105300) |
| + 6-step roots | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14357-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207135221) |
| OKLS, recommended settings | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14358-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207141210) |
| OKLS, short run, same time as Muon | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14365-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207143153) |
| OKLS, long run, same time as Muon | [W&B run](https://wandb.ai/marin-community/belay-wn/runs/bs-r14373-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-ta-1207154253) |

## Credits

This is an independent implementation. It was written from the published equations.
No code was copied from the reference release, which has no license.
The float64 test reference was also written from the equations.

It builds on:

- Online KL-Shampoo, by Tilde Research.
  - The update, its start-up rule and its default settings (β1 = 0.9684, β2 = 0.9482, ε = 1e-9).
  - Reference release: github.com/tilde-research/online-kl-shampoo-release.
- KL-Shampoo (arXiv:2509.03378).
  - The Kullback–Leibler view of Shampoo's two factors.
- CANS, Chebyshev-accelerated Newton–Schulz (arXiv:2506.10935).
  - The idea of a separate polynomial for each step of the root computation.
  - The schedules in this package are our own.
- DASH (arXiv:2602.02016).
  - Doing same-shape blocks in one batch.
  - Scaling by an upper bound on the largest eigenvalue.
- The eigenvalue bound combines two classical bounds: Wolkowicz–Styan (1980) and Collatz–Wielandt.

## License

Apache-2.0. See [LICENSE](LICENSE).
