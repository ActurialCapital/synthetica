<p align="center"><img src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/logo.png" alt="synthetica" width="90%"></p>

| Overview | |
|---|---|
| **Open Source** |  [![BSD 3-clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://github.com/ActurialCapital/synthetica/blob/main/LICENSE) |
| **Code** |  [![!pypi](https://img.shields.io/pypi/v/python-synthetica?color=orange)](https://pypi.org/project/python-synthetica/) [![!python-versions](https://img.shields.io/pypi/pyversions/python-synthetica)](https://www.python.org/) |
| **CI/CD** | [![!codecov](https://img.shields.io/codecov/c/github/ActurialCapital/synthetica?label=codecov&logo=codecov)](https://codecov.io/gh/ActurialCapital/synthetica) |
| **Downloads** | ![PyPI - Downloads](https://img.shields.io/pypi/dw/python-synthetica) ![PyPI - Downloads](https://img.shields.io/pypi/dm/python-synthetica) [![Downloads](https://static.pepy.tech/personalized-badge/python-synthetica?period=total&units=international_system&left_color=grey&right_color=blue&left_text=cumulative%20(pypi))](https://pepy.tech/project/python-synthetica) |

**synthetica** generates synthetic time series: prices, rates and signals from fifteen stochastic
models, with seeds that reproduce exactly, dependence across paths from a correlation matrix or
any vine copula, legs cointegrated with a known half-life, regimes that switch between models and their
dependence, and OHLC bars around the closes. Use it
to test trading and forecasting code on data whose true properties you know.

Each model takes an exact step where the maths allows it (GBM, Merton, Seasonal, Ornstein–Uhlenbeck) and a
published low-bias scheme where it does not (Heston, CIR), and each has a property test that checks
it against its closed form.

**Contents:** [Installation](https://github.com/ActurialCapital/synthetica#installation) · [Quick start](https://github.com/ActurialCapital/synthetica#quick-start) ·
[How it works](https://github.com/ActurialCapital/synthetica#how-it-works) · [Models](https://github.com/ActurialCapital/synthetica#models) · [Dependence across paths](https://github.com/ActurialCapital/synthetica#dependence-across-paths) ·
[Cointegration](https://github.com/ActurialCapital/synthetica#cointegration) · [OHLC bars](https://github.com/ActurialCapital/synthetica#ohlc-bars) · [Regimes](https://github.com/ActurialCapital/synthetica#regimes) · [Charts](https://github.com/ActurialCapital/synthetica#charts) · [Reproducibility](https://github.com/ActurialCapital/synthetica#reproducibility) ·
[Testing](https://github.com/ActurialCapital/synthetica#testing) · [Contributing](https://github.com/ActurialCapital/synthetica#contributing) · [License](https://github.com/ActurialCapital/synthetica#license)

## Installation

```sh
pip install python-synthetica
```

Python 3.11 or later, with numpy ≥ 1.26.4, pandas ≥ 2.2.2 and scipy ≥ 1.13.1. Copulas take any
copula object; [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib)'s work as they are
(`pip install pyvinecopulib`). Charts need plotly: `pip install "python-synthetica[plot]"`.

## Quick start

```python
import synthetica as sth

model = sth.GeometricBrownianMotion(length=252, num_paths=5, seed=42)
prices = model.transform()
prices.sth.paths(labels=True)  # the chart below (pip install "python-synthetica[plot]")
```

`transform()` returns a pandas DataFrame with one row per step and one column per path
(`path_1` … `path_5`), indexed by daily dates that end today. With one path it returns a Series.
Pass a `pd.DatetimeIndex` as `length` to choose the dates yourself. Every model works the same
way: build it with its parameters and a `seed`, then call `transform()`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/quickstart-dark.svg">
  <img alt="Five GBM price paths over one year from 100, three in colour and two in grey; path_2 ends near 118, path_5 near 97" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/quickstart-light.svg" width="100%">
</picture>

Five paths at the defaults (drift μ = 5.8% and volatility σ = 12.5% a year), each starting from 100.
Drawn with `prices.sth.paths(labels=True)`.

## How it works

```mermaid
flowchart TD
    seed(["seed"])
    seed --> s0["stream 0: white noise<br/>cached in model.white_noise"]
    seed --> s2["stream 2: copula draws"]
    seed --> s1["stream 1: the model's own draws<br/>variance shocks,<br/>stable draws, inputs"]
    seed --> s3["stream 3: the cycle"]
    seed --> s4["stream 4: the jumps"]
    seed --> s5["stream 5: OHLC bars<br/>stream 8: around a session jump"]
    seed --> s6["stream 6: the regime chain<br/>stream 7: each regime's seed"]
    s0 -- "default" --> ind["independent shocks"]
    s0 -- "matrix=" --> chol["Cholesky factor:<br/>Gaussian dependence"]
    s2 -- "copula=" --> cop["any copula: its sample(n, seeds),<br/>then the inverse normal CDF"]
    ind --> step["the model's step"]
    chol --> step
    cop --> step
    s1 --> step
    s3 --> step
    s4 --> step
    s6 -- "Regimes" --> step
    step --> out["prices from 100, or levels"]
    out -- "ohlc=" --> bars["open, high, low<br/>around the closes"]
    s5 --> bars
    out --> pdx["pandas Series or DataFrame<br/>indexed by dates"]
    bars --> pdx
```

Every random number comes from `seed`, split into nine independent numpy streams, so the draws of
one stream never shift another's. Stream 0 is the white noise, normal with mean `mean` and standard
deviation `sigma * sqrt(delta)`, drawn once and cached in `model.white_noise`; stream 1 holds each
model's own draws (Heston's shocks, the stable draws, NARMA's inputs); stream 2 feeds a copula;
stream 3 drives the cycle and stream 4 the jumps, in every model that has them, stream 5 the
OHLC bars (stream 8 the bars around a session jump), and in `Regimes` stream 6 the regime chain and
stream 7 each regime's model's seed. Across paths the
noise is independent by default; `matrix` mixes it with its Cholesky factor (around `mean`, so each
path keeps its mean and scale), and `copula` replaces it with the copula's draws, mapped through the
inverse normal CDF to the same mean and scale. Each model then runs its own step on that noise: the
price models return prices that start from 100 (from `start_value` for `Heston` and the models built
on it), and `MeanReverting`, `CIR`, `AutoRegressive` and `NARMA` return levels.
`Heston`, `LevyStable` and `NARMA` draw their shocks, and their copula draws, from stream 1 and
apply `matrix` or `copula` in their own way, which their sections describe.

## Models

| Model | Simulates | Returns | Main parameters |
|---|---|---|---|
| [`GeometricBrownianMotion`](https://github.com/ActurialCapital/synthetica#gbm) | prices with a constant drift and volatility | prices from 100 | `mu`, `sigma` |
| [`Heston`](https://github.com/ActurialCapital/synthetica#heston) | prices whose variance is random and mean-reverting | prices from `start_value`, and `variance` | `rf`, `kappa`, `theta`, `nu`, `rho`, `vol0` |
| [`Merton`](https://github.com/ActurialCapital/synthetica#merton) | prices with random jumps | prices from 100 | `mu`, `sigma`, `lmbda`, `jump_mu`, `var` |
| [`LevyStable`](https://github.com/ActurialCapital/synthetica#levy) | prices with heavy-tailed, α-stable returns | prices from 100 | `alpha`, `beta`, `sigma` |
| [`Seasonal`](https://github.com/ActurialCapital/synthetica#seasonal) | prices around a fixed season, the same every year | prices from 100 | `mu`, `sigma`, `amplitude`, `omega`, `peak` |
| [`Cyclical`](https://github.com/ActurialCapital/synthetica#cyclical) | prices around random cycles of variable length | prices from 100, and `cycle` | `mu`, `sigma`, `amplitude`, `period`, `halflife` |
| [`Bates`](https://github.com/ActurialCapital/synthetica#bates) | Heston's random volatility with Merton's jumps | prices from `start_value`, and `variance` | Heston's, and `lmbda`, `jump_mu`, `var` |
| [`SeasonalHeston`](https://github.com/ActurialCapital/synthetica#seasonal-heston) | Heston's random volatility around a fixed season | prices from `start_value`, and `variance` | Heston's, and `amplitude`, `omega`, `peak` |
| [`CyclicalHeston`](https://github.com/ActurialCapital/synthetica#cyclical-heston) | Heston's random volatility around random cycles | prices from `start_value`, `variance` and `cycle` | Heston's, and `amplitude`, `period`, `halflife` |
| [`SeasonalMerton`](https://github.com/ActurialCapital/synthetica#seasonal-merton) | Merton's jumps around a fixed season | prices from 100 | Merton's, and `amplitude`, `omega`, `peak` |
| [`CyclicalMerton`](https://github.com/ActurialCapital/synthetica#cyclical-merton) | Merton's jumps around random cycles | prices from 100, and `cycle` | Merton's, and `amplitude`, `period`, `halflife` |
| [`MeanReverting`](https://github.com/ActurialCapital/synthetica#ou) | a level pulled back to μ (Ornstein–Uhlenbeck) | levels | `mu`, `kappa`, `sigma` |
| [`CIR`](https://github.com/ActurialCapital/synthetica#cir) | a rate pulled back to μ that never goes below zero | rates ≥ 0 | `mu`, `kappa`, `sigma` |
| [`AutoRegressive`](https://github.com/ActurialCapital/synthetica#ar) | an autoregressive signal of any order | levels | `ar` |
| [`NARMA`](https://github.com/ActurialCapital/synthetica#narma) | a nonlinear benchmark signal driven by random inputs | levels | `n`, `a`, `stabilize` |

Every model takes `length` (a number of steps or a `pd.DatetimeIndex`), `num_paths` and `seed`, and
`transform(matrix=None, copula=None)` returns a DataFrame with one column per path, or a Series for
one path. The first row is one step after the start. `Regimes` switches between the price models
over time: see [Regimes](https://github.com/ActurialCapital/synthetica#regimes).

<a name="gbm"></a>

### Geometric Brownian motion · `GeometricBrownianMotion`

Prices whose log returns are independent and normal, with a constant drift and volatility: the
Black-Scholes model. It has no fat tails, no volatility clustering and no jumps, which makes it the
baseline to test a strategy against and the base the other price models build on.

```math
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
```

What the code does each step (exact for any step size, Δ = `delta`):

```math
S_k = S_{k-1}\exp\!\Big(\text{mean} + \big(\mu - \tfrac{1}{2}\sigma^2\big)\Delta + \sigma\sqrt{\Delta}\,Z_k\Big),\qquad Z_k \sim N(0, 1),\quad S_0 = 100
```

| Parameter | Meaning | Default |
|---|---|---|
| `mu` | drift, per year: $`E[S_t] = S_0e^{\mu t}`$ | `0.058` |
| `sigma` | volatility of the log returns, per year | `0.125` |
| `delta` | step length, in years (1/252 is one trading day) | `1/252` |
| `mean` | constant added to every log return; keep 0 for a pure GBM | `0` |

```python
import numpy as np
import synthetica as sth

gbm = sth.GeometricBrownianMotion(length=252, num_paths=400, mu=0.08, sigma=0.2, seed=7)
prices = gbm.transform()  # 252 x 400 DataFrame; row 0 is one step after S0 = 100
t = np.arange(1, 253) / 252                  # each row's time, in years
prices.sth.fan(mean=100 * np.exp(0.08 * t))  # the chart below: the exact mean S0 exp(mu t)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/gbm-dark.svg">
  <img alt="Fan of 400 GBM price paths over one year: a 5 to 95 percent band, the median, six thin sample paths and the exact mean rising at mu" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/gbm-light.svg" width="100%">
</picture>

The band holds the middle 90% of 400 paths; the median grows at μ − σ²/2 and stays below the mean,
which grows at μ. Drawn with `prices.sth.fan(mean=100 * np.exp(0.08 * t))`.
**Tested:** `test_gbm_moments` checks on 4,000 paths that the log returns have mean
$`(\mu - \sigma^2/2)\Delta`$ and variance $`\sigma^2\Delta`$ and that $`S_T/S_0`$ averages $`e^{\mu T}`$, and
`test_gbm` checks that their skewness and excess kurtosis are within 5 standard errors of a normal's 0.

<a name="heston"></a>

### Heston stochastic volatility · `Heston`

Prices whose variance is itself random: it reverts to a long-run level, and its shocks are
correlated with the price shocks. This gives volatility clustering and fat-tailed returns, which GBM
lacks. Use it when a strategy's results depend on calm and volatile regimes.

```math
\begin{aligned}
dS_t &= r\,S_t\,dt + \sqrt{v_t}\,S_t\,dW^S_t \\
dv_t &= \kappa\,(\theta - v_t)\,dt + \nu\sqrt{v_t}\,dW^v_t, \qquad dW^S_t\,dW^v_t = \rho\,dt
\end{aligned}
```

What the code does each step (Euler with full truncation for the variance, Lord et al. (2010), and a
log-Euler step for the price, Δ = `delta`):

```math
\begin{aligned}
v^+ &= \max(v_{k-1}, 0) \\
S_k &= S_{k-1}\exp\!\Big(\big(r - \tfrac{1}{2}v^+\big)\Delta + \sqrt{v^+\Delta}\,Z^S_k\Big) \\
v_k &= v_{k-1} + \kappa\,(\theta - v^+)\,\Delta + \nu\sqrt{v^+\Delta}\,Z^v_k, \qquad \operatorname{corr}(Z^S_k, Z^v_k) = \rho
\end{aligned}
```

The variance $`v_k`$ may go below zero inside the recursion; only its positive part $`v^+`$ enters the
drift and the diffusion, so the next step pulls it back up. At the defaults
$`2\kappa\theta = 0.24 < \nu^2 = 0.36`$ (the Feller condition fails), so the variance does reach zero,
and on those steps the return is exactly $`r\Delta`$ with no shock. After `transform`, the `variance`
attribute holds the variance behind each step's return, $`v^+`$, with 0 where it hit zero.

| Parameter | Meaning | Default |
|---|---|---|
| `rf` | $`r`$, the drift of the price, per year: prices are risk-neutral, $`E[S_T] = S_0e^{rT}`$ | `0.02` |
| `kappa` | $`\kappa`$, speed at which the variance reverts to `theta`, per year | `3` |
| `theta` | $`\theta`$, long-run variance (a variance: 0.20² is 20% volatility) | `0.20**2` |
| `nu` | $`\nu`$, volatility of the variance | `0.6` |
| `rho` | $`\rho`$, correlation of the price and variance shocks (equity data usually gives ρ < 0) | `0.7` |
| `vol0` | $`v_0`$, starting variance (a variance, not a volatility) | `0.25**2` |
| `start_value` | $`S_0`$, starting price | `100.0` |
| `delta` | step length, in years | `1/252` |
| `mean`, `sigma` | accepted for a common signature, not used by this model | `0`, `0.125` |

`transform(matrix=...)` correlates both the price and the variance shocks across paths.
`transform(copula=...)` drives only the price shocks $`Z^S`$ across paths; each variance shock keeps
its correlation ρ with its own price shock. The returns are $`\sqrt{v^+\Delta}\,Z^S`$ plus drift, so
their own dependence is weaker than the copula's (Kendall's τ about 0.08 lower at the defaults).
`(return - (rf - variance / 2) * delta) / sqrt(variance * delta)` gives the shocks back, which carry
the copula exactly; skip the steps where `variance` is 0.

```python
import synthetica as sth

h = sth.Heston(length=504, num_paths=5, seed=4)  # default parameters
prices = h.transform()
variance = h.variance  # the variance behind each step's return, 0 where it hit zero
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/heston-dark.svg">
  <img alt="Two stacked panels over two years: five Heston price paths, and below their variance, which swings from zero to five times its long-run level" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/heston-light.svg" width="100%">
</picture>

The variance reverts to θ = 0.04 but swings from zero to five times θ, and each path's sits at zero
on some steps (from 1 to 20 of them), where its price moves only by the drift. Drawn with
`prices.sth.paths(model=h)`, which adds the model's `variance` below.
**Tested:** `test_heston_martingale_and_variance` checks, with ν = 1 so the variance hits zero often,
that $`E[S_T] = S_0e^{rT}`$ and that the summed squared log returns match
$`\theta T + (v_0 - \theta)(1 - e^{-\kappa T})/\kappa`$, and `test_copula_own_innovations` checks that
the recovered price shocks carry the copula's Kendall's τ.

<a name="merton"></a>

### Merton jump diffusion · `Merton`

GBM plus jumps: at random times the log price jumps by a normally distributed amount. Returns get fat
tails and gaps that a diffusion cannot produce. Use it to test a strategy against sudden moves, such
as a stop that cannot fill at its level.

```math
\begin{aligned}
\frac{dS_t}{S_{t^-}} &= (\mu - \lambda\bar{k})\,dt + \sigma\,dW_t + d\Big(\sum_{j=1}^{N_t}(Y_j - 1)\Big) \\
N_t &\sim \text{Poisson}(\lambda t), \qquad \log Y_j \sim N(\mu_J, v_J), \qquad \bar{k} = e^{\mu_J + v_J/2} - 1
\end{aligned}
```

What the code does each step (exact on the time grid, Glasserman (2004), §3.5.1, Δ = `delta`):

```math
\begin{aligned}
N_k &\sim \text{Poisson}(\lambda\Delta), \qquad J_k = N_k\,\mu_J + \sqrt{N_k\,v_J}\;Z^J_k \\
S_k &= S_{k-1}\exp\!\Big(\text{mean} + \big(\mu - \tfrac{1}{2}\sigma^2 - \lambda\bar{k}\big)\Delta + \sigma\sqrt{\Delta}\,Z_k + J_k\Big),\qquad S_0 = 100
\end{aligned}
```

$`N_k`$ normal jumps sum to one normal with mean $`N_k\mu_J`$ and variance $`N_kv_J`$, so one draw covers
every jump in the step. The term $`-\lambda\bar{k}`$ compensates the jumps, so $`E[S_T] = S_0e^{\mu T}`$
whatever the jump parameters; with negative jumps, the drift between jumps is above μ.

| Parameter | Meaning | Default |
|---|---|---|
| `mu` | drift, per year: $`E[S_T] = S_0e^{\mu T}`$, jumps included | `0.058` |
| `sigma` | volatility of the diffusion part, per year | `0.125` |
| `lmbda` | $`\lambda`$, expected number of jumps per unit of time (per year when `delta` is 1/252) | `1.0` |
| `jump_mu` | $`\mu_J`$, mean jump size, in log | `-0.05` |
| `var` | $`v_J`$, variance of the jump size, in log (0.01 is a 10% standard deviation) | `0.01` |
| `delta` | step length, in years | `1/252` |
| `mean` | constant added to every log return; keep 0 | `0` |

```python
import synthetica as sth

kw = dict(length=756, mu=0.08, sigma=0.15, seed=1)
model = sth.Merton(lmbda=4, jump_mu=-0.06, var=0.03**2, **kw)
merton = model.transform()
gbm = sth.GeometricBrownianMotion(**kw).transform()  # same seed: the same diffusion shocks
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/merton-dark.svg">
  <img alt="One Merton price path over three years with its twelve jumps marked as dots: the price drops at most of them and climbs between them" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/merton-light.svg" width="100%">
</picture>

The dots are the path's twelve jumps, as many as it expects in three years; between them it climbs
faster than μ, because its drift carries $`-\lambda\bar{k} \approx`$ +23% a year to pay for them. Drawn
with `merton.sth.paths(model=model)`, which marks the model's `jumps`.
**Tested:** `test_merton_moments` checks, with λ = 25 jumps a year, that $`E[S_T] = S_0e^{\mu T}`$ and
that the per-step variance is $`\sigma^2\Delta + \lambda\Delta(\mu_J^2 + v_J)`$, and `test_merton`
checks that the log returns have fat tails: excess kurtosis above 10, where GBM's is 0.1.

<a name="levy"></a>

### Lévy stable · `LevyStable`

Prices whose log returns are α-stable: heavy-tailed, and with infinite variance when α < 2, so a
single day can move the price by tens of percent. α = 2 is the normal case, and a lower α gives
fatter tails. Use it to test a strategy against crashes and jumps that a normal model treats as
impossible.

```math
S_t = S_0\, e^{L_t}, \qquad L_{t+\Delta} - L_t \sim \mathrm{Stable}\big(\alpha,\ \beta,\ \text{scale } \sigma\,\Delta^{1/\alpha}\big),\ \text{independent of the past}
```

What the code does each step (exact draws from scipy's `levy_stable` in its S1 parameterization, Δ = `delta`):

```math
r_k \sim \mathrm{Stable}_{S1}\big(\alpha,\ \beta,\ \text{loc} = \text{mean},\ \text{scale} = \sigma\,\Delta^{1/\alpha}\big), \qquad S_k = 100\,\exp\Big(\sum_{j=1}^{k} r_j\Big)
```

A step's scale grows as Δ^(1/α), not √Δ, because a stable process is self-similar with index 1/α.
With α = 2 a step is normal with standard deviation σ√(2Δ), so `sigma` is not GBM's volatility.
Prices are the exponential of the summed returns, so one extreme draw multiplies the price by
e^r: with a small α or a large σ, prices can reach extreme values, even 0 or infinity in floating point.

`transform(matrix=...)` and `transform(copula=...)` make the paths dependent by rank reordering
(Iman–Conover). Each path keeps its own stable draws, put in the order of the ranks of correlated
normals or of the copula's draws, so every path stays exactly iid stable: with the same seed, a
path holds the same values with or without dependence, only in a different order. With α < 2 the
variance is infinite, so a matrix cannot set a linear correlation; it sets a Gaussian copula,
with Kendall's τ = (2/π) arcsin ρ.

| Parameter | Meaning | Default |
|---|---|---|
| `mean` | location of each step's log return, per step (its mean when α > 1) | `0` |
| `delta` | time step Δ (years) | `1/252` |
| `sigma` | scale per unit of time; a step has scale σΔ^(1/α) | `0.125` |
| `alpha` | stability index in (0, 2]: lower means heavier tails, 2 is normal | `1.68` |
| `beta` | skewness in [−1, 1]; 0 is symmetric | `0.01` |

```python
import numpy as np
import synthetica as sth

prices = sth.LevyStable(20_000, alpha=1.7, seed=2).transform()
returns = np.log(prices).diff()
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/levy-dark.svg">
  <img alt="Share of 20,000 Lévy stable daily log returns larger than x, on a log scale, against a normal with the same median and interquartile range: the Lévy curve declines slowly as a power law while the normal curve falls off a cliff before x reaches 3%" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/levy-light.svg" width="100%">
</picture>

The share of days with a move larger than x falls like a power law for Lévy returns and drops off
a cliff for a normal with the same median and interquartile range: beyond 5%, about 1 day in 170
against 1 in 3 trillion, and the largest Lévy move is 40%. Drawn with `prices.sth.tails()`.
**Tested:** each path's log returns match the stable quantiles for scale σΔ^(1/α) within five
standard errors, and a correlation matrix ρ gives Kendall's τ = (2/π) arcsin ρ between paths.

<a name="seasonal"></a>

### Seasonal GBM · `Seasonal`

Prices that follow a GBM around a fixed seasonal cycle: the same high and low season every year,
on every path, like gas prices that peak each winter. The drift and the noise are a GBM's; the
season moves the price above and below that trend. Use it to test a strategy that must not mistake
a calendar pattern for a signal, or one that trades the season.

```math
\log S_t = \log S_0 + \big(\mu - \tfrac{1}{2}\sigma^2\big)t + \sigma W_t + A\big(\cos(2\pi\omega(t - \text{peak})) - \cos(2\pi\omega\,\text{peak})\big)
```

What the code does each step (exact, Δ = `delta`, $`t_k = k\Delta`$):

```math
\log S_k = \log S_{k-1} + \text{mean} + \big(\mu - \tfrac{1}{2}\sigma^2\big)\Delta + \sigma\sqrt{\Delta}\,Z_k + A\big(\cos(2\pi\omega(t_k - \text{peak})) - \cos(2\pi\omega(t_{k-1} - \text{peak}))\big),\qquad S_0 = 100
```

The season is a known curve, so the step is exact, and the mean is the trend times a seasonal factor:
$`E[S_t] = S_0e^{\mu t}e^{A(\cos(2\pi\omega(t - \text{peak})) - \cos(2\pi\omega\,\text{peak}))}`$. The season is measured
from where the series starts: with `peak = 0` the series starts at its high and the mean stays below
the trend, while a `peak` a quarter of a cycle in starts it mid-season and the mean swings evenly
around the trend.

| Parameter | Meaning | Default |
|---|---|---|
| `mu` | drift, per year: the trend the season moves around | `0.058` |
| `sigma` | volatility of the log price, per year | `0.125` |
| `amplitude` | $`A`$, the seasonal swing of the log price (0.1 is about ±10%) | `0.1` |
| `omega` | $`\omega`$, seasonal cycles per unit of time: 1 is annual, 4 quarterly | `1.0` |
| `peak` | when in the cycle the season is highest, in units of time from the start | `0.0` |
| `delta` | step length, in years | `1/252` |
| `mean` | constant added to every log return; keep 0 | `0` |

```python
import synthetica as sth

model = sth.Seasonal(756, 400, mu=0.05, sigma=0.15, amplitude=0.15, omega=1.0, peak=0.25, seed=3)
prices = model.transform()
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-dark.svg">
  <img alt="A band of 400 seasonal GBM price paths over three years, with the exact mean and the median rising and falling every year" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-light.svg" width="100%">
</picture>

The exact mean (orange) peaks at the same time every year, around a GBM trend of 5% a year; the band
holds the middle 90% of 400 paths. Drawn with `prices.sth.fan(mean=...)`, the mean from the formula
above.
**Tested:** on 20,000 paths, the mean price matches $`E[S_t]`$ above at five dates through the cycle.

<a name="cyclical"></a>

### Cyclical GBM · `Cyclical`

Prices that follow a GBM around a random cycle: booms and busts that last about `period` years, but
each cycle differs in length and size, and each path has its own timing, like a business or a credit
cycle. Unlike `Seasonal`, nothing repeats exactly. Use it to test a strategy across regimes that come
back without a fixed calendar.

```math
\log S_t = \log S_0 + \big(\mu - \tfrac{1}{2}\sigma^2\big)t + \sigma W_t + c_t - c_0 - A^2\big(1 - \rho^{k}\cos(\lambda k)\big),\qquad k = t/\Delta
```

The cycle $`c_t`$ is Harvey's (1989) stochastic cycle, the one statsmodels' `UnobservedComponents` uses.
What the code does each step, with $`\lambda = 2\pi\Delta/\text{period}`$, $`\rho = 2^{-\Delta/\text{halflife}}`$ and two
independent shocks $`\kappa_k, \kappa^*_k \sim N(0, A^2(1 - \rho^2))`$:

```math
\begin{pmatrix} c_k \\ c^*_k \end{pmatrix} = \rho \begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda \end{pmatrix} \begin{pmatrix} c_{k-1} \\ c^*_{k-1} \end{pmatrix} + \begin{pmatrix} \kappa_k \\ \kappa^*_k \end{pmatrix}
```

Each step turns the pair by the angle λ, so a full turn takes `period`, and shrinks it by ρ, so a
cycle's shape fades over `halflife` while the shocks keep new cycles coming. The cycle starts from its
long-run law, so each path has its own phase and size; it has standard deviation $`A`$ and
autocorrelation $`\rho^k\cos(\lambda k)`$ at a lag of k steps. The last term of the log price takes out the
cycle's lift on the mean, so $`E[S_t] = S_0e^{\mu t}`$ as in a GBM. After `transform`, the `cycle`
attribute holds $`c_k`$ behind each row. `matrix` and `copula` tie the GBM shocks across paths; the
cycles stay independent.

| Parameter | Meaning | Default |
|---|---|---|
| `mu` | drift, per year: $`E[S_t] = S_0e^{\mu t}`$ | `0.058` |
| `sigma` | volatility of the GBM part, per year | `0.125` |
| `amplitude` | $`A`$, the cycle's typical size in log price (its standard deviation) | `0.15` |
| `period` | the typical length of one cycle, in years | `4.0` |
| `halflife` | how long a cycle keeps its shape, in years: long gives regular cycles, short irregular ones | `3.0` |
| `delta` | step length, in years | `1/252` |
| `mean` | constant added to every log return; keep 0 | `0` |

```python
import synthetica as sth

model = sth.Cyclical(12 * 252, 3, mu=0.05, sigma=0.12, amplitude=0.2, period=4.0, halflife=4.0, seed=8)
prices = model.transform()
cycle = model.cycle  # the cycle behind each row, in log price
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-dark.svg">
  <img alt="Two stacked panels over twelve years: three cyclical GBM price paths, and below their cycles, each lasting about four years with its own timing and size" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-light.svg" width="100%">
</picture>

Three paths over 12 years: their cycles last about four years, each with its own timing and size,
and the prices carry them on top of the trend. Drawn with `model.transform().sth.paths(model=model)`,
which adds the model's `cycle` below.
**Tested:** on 2,000 paths, the cycle's standard deviation is `amplitude`, its autocorrelation is
$`\rho^k\cos(\lambda k)`$ at a quarter, one and two years, and the mean price is $`S_0e^{\mu t}`$.

<a name="bates"></a>

### Bates stochastic volatility with jumps · `Bates`

Heston's prices with Merton's jumps ([Bates, 1996](https://doi.org/10.1093/rfs/9.1.69)): volatility
that clusters and sudden gaps, the two features equity returns show together. Use it to test a
strategy against calm and volatile stretches and crashes at once.

```math
\begin{aligned}
\frac{dS_t}{S_{t^-}} &= (r - \lambda\bar{k})\,dt + \sqrt{v_t}\,dW^S_t + d\Big(\sum_{j=1}^{N_t}(Y_j - 1)\Big) \\
dv_t &= \kappa\,(\theta - v_t)\,dt + \nu\sqrt{v_t}\,dW^v_t, \qquad dW^S_t\,dW^v_t = \rho\,dt
\end{aligned}
```

What the code does each step: Heston's step, plus Merton's compensated jump (Δ = `delta`):

```math
\log S_k = \log S_{k-1} + \big(r - \tfrac{1}{2}v^+\big)\Delta + \sqrt{v^+\Delta}\,Z^S_k + J_k - \lambda\bar{k}\Delta
```

with $`v^+`$ and $`Z^S_k`$ as in [Heston](https://github.com/ActurialCapital/synthetica#heston) and $`J_k`$, $`\bar{k}`$ as in [Merton](https://github.com/ActurialCapital/synthetica#merton). The jumps
are compensated, so $`E[S_T] = S_0e^{rT}`$ whatever the jump parameters.

It takes Heston's parameters (`rf`, `kappa`, `theta`, `nu`, `rho`, `vol0`, `start_value`, by position or
keyword) and Merton's jumps as keywords:

| Parameter | Meaning | Default |
|---|---|---|
| `lmbda` | $`\lambda`$, expected number of jumps per year | `1.0` |
| `jump_mu` | $`\mu_J`$, mean jump size, in log | `-0.05` |
| `var` | $`v_J`$, variance of the jump size, in log | `0.01` |

`variance` holds Heston's variance behind each step. `matrix` and `copula` tie the price shocks
across paths, as in Heston; the jumps stay independent. With one seed, `Bates` is `Heston`'s path
with `Merton`'s jumps.

```python
import synthetica as sth

kw = dict(length=756, num_paths=2, rho=-0.7, seed=2)
model = sth.Bates(lmbda=4, jump_mu=-0.06, var=0.03**2, **kw)
bates = model.transform()
heston = sth.Heston(**kw).transform()  # same seed: the same paths without the jumps
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/bates-dark.svg">
  <img alt="Two stacked panels over three years: two Bates price paths with their jumps marked as dots, ten each, and below their variance, which swings from zero to five times its long-run level" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/bates-light.svg" width="100%">
</picture>

The dots are each path's ten jumps, as many as λ = 4 a year gives in three years; the variance below
swings from zero to five times θ, and the paths end far apart (75 and 137). Drawn with
`bates.sth.paths(model=model)`.
**Tested:** `test_bates_mean` checks, with 25 jumps a year, that $`E[S_T] = S_0e^{rT}`$, and
`test_combined_models` that `Bates / Heston` equals `Merton / GeometricBrownianMotion` path by path
with one seed.

<a name="seasonal-heston"></a>

### Seasonal Heston · `SeasonalHeston`

Heston's random volatility around Seasonal's fixed season: the same high and low season every year,
with volatility that comes in bursts. Use it for seasonal markets whose volatility clusters, such
as energy.

```math
\log S_k = \log H_k + A\big(\cos(2\pi\omega(t_k - \text{peak})) - \cos(2\pi\omega\,\text{peak})\big)
```

with $`H_k`$ Heston's price for the same seed and the season as in [Seasonal](https://github.com/ActurialCapital/synthetica#seasonal). The season
is not random, so $`E[S_t] = S_0e^{rt}`$ times the seasonal factor.

It takes Heston's parameters, by position or keyword, and Seasonal's as keywords:

| Parameter | Meaning | Default |
|---|---|---|
| `amplitude` | $`A`$, the seasonal swing of the log price | `0.1` |
| `omega` | $`\omega`$, seasonal cycles per year | `1.0` |
| `peak` | when in the cycle the season is highest, in years from the start | `0.0` |

`variance` holds Heston's variance; `matrix` and `copula` act as in Heston.

```python
import synthetica as sth

model = sth.SeasonalHeston(756, 400, rho=-0.7, amplitude=0.15, peak=0.25, seed=3)
prices = model.transform()
variance = model.variance
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-heston-dark.svg">
  <img alt="A band of 400 seasonal Heston price paths over three years with the exact mean peaking every year" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-heston-light.svg" width="100%">
</picture>

The exact mean (orange) peaks every year around Heston's trend $`S_0e^{rt}`$, and the band holds the
middle 90% of 400 paths. Drawn with `prices.sth.fan(mean=...)`.
**Tested:** `test_combined_models` checks that `SeasonalHeston / Heston` equals
`Seasonal / GeometricBrownianMotion` path by path with one seed.

<a name="cyclical-heston"></a>

### Cyclical Heston · `CyclicalHeston`

Heston's random volatility around Cyclical's random cycle: booms and busts of about `period` years,
each path with its own timing and size, and volatility that clusters. Use it to test a strategy
across business cycles whose calm and volatile stretches do not follow the cycle.

```math
\log S_k = \log H_k + c_k - c_0 - A^2\big(1 - \varrho^{k}\cos(\lambda k)\big)
```

with $`H_k`$ Heston's price for the same seed and $`c_k`$ the cycle as in [Cyclical](https://github.com/ActurialCapital/synthetica#cyclical), whose
damping is written $`\varrho = 2^{-\Delta/\text{halflife}}`$ here to keep $`\rho`$ for Heston. The cycle's
lift is taken out, so $`E[S_t] = S_0e^{rt}`$.

It takes Heston's parameters, by position or keyword, and Cyclical's as keywords:

| Parameter | Meaning | Default |
|---|---|---|
| `amplitude` | $`A`$, the cycle's typical size in log price | `0.15` |
| `period` | the typical length of one cycle, in years | `4.0` |
| `halflife` | how long a cycle keeps its shape, in years | `3.0` |

`variance` holds Heston's variance and `cycle` the cycle behind each row. `matrix` and `copula` tie
the price shocks across paths; the cycles stay independent.

```python
import synthetica as sth

model = sth.CyclicalHeston(12 * 252, 3, rho=-0.7, amplitude=0.2, period=4.0, halflife=4.0, seed=8)
prices = model.transform()
cycle, variance = model.cycle, model.variance
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-heston-dark.svg">
  <img alt="Three stacked panels over twelve years: three cyclical Heston price paths, each path's own variance in bursts, and their cycles of about four years" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-heston-light.svg" width="100%">
</picture>

Three paths over 12 years: each has its own variance (middle), in bursts up to 0.2–0.28, and its own
cycle of about four years (bottom), so the paths end far apart, from 75 to 384. Drawn with
`model.transform().sth.paths(model=model)`, which adds the model's `variance` and `cycle`.
**Tested:** `test_combined_models` checks that `CyclicalHeston / Heston` equals
`Cyclical / GeometricBrownianMotion` path by path with one seed (the same cycle).

<a name="seasonal-merton"></a>

### Seasonal Merton · `SeasonalMerton`

Merton's jumps around Seasonal's fixed season: a seasonal price that can gap. Use it to test a
seasonal strategy against sudden moves, such as a stop that cannot fill at its level.

```math
\log S_k = \log M_k + A\big(\cos(2\pi\omega(t_k - \text{peak})) - \cos(2\pi\omega\,\text{peak})\big)
```

with $`M_k`$ Merton's price for the same seed. The jumps are compensated and the season is not
random, so $`E[S_t] = 100\,e^{\mu t}`$ times the seasonal factor.

It takes Merton's parameters (`mu`, `sigma`, `lmbda`, `jump_mu`, `var`, by position or keyword) and
Seasonal's `amplitude`, `omega` and `peak` as keywords, with Seasonal's defaults.

```python
import synthetica as sth

model = sth.SeasonalMerton(756, 2, mu=0.05, sigma=0.15, lmbda=4, jump_mu=-0.06, var=0.03**2,
                           amplitude=0.15, peak=0.25, seed=3)
prices = model.transform()
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-merton-dark.svg">
  <img alt="Two seasonal Merton price paths over three years that peak every year and drop at their jumps, marked as dots" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/seasonal-merton-light.svg" width="100%">
</picture>

Both paths rise and fall with the season every year and drop at their jumps (15 and 12 in three
years, dots), climbing a little faster between them. Drawn with
`model.transform().sth.paths(model=model)`.
**Tested:** `test_combined_models` checks that `SeasonalMerton / Merton` equals
`Seasonal / GeometricBrownianMotion` path by path with one seed.

<a name="cyclical-merton"></a>

### Cyclical Merton · `CyclicalMerton`

Merton's jumps around Cyclical's random cycle: business cycles with crashes. Use it to test a
strategy across cycles of variable length when single days can gap.

```math
\log S_k = \log M_k + c_k - c_0 - A^2\big(1 - \varrho^{k}\cos(\lambda k)\big)
```

with $`M_k`$ Merton's price for the same seed and $`c_k`$ the cycle as in [Cyclical](https://github.com/ActurialCapital/synthetica#cyclical). The
jumps are compensated and the cycle's lift is taken out, so $`E[S_t] = 100\,e^{\mu t}`$.

It takes Merton's parameters, by position or keyword, and Cyclical's `amplitude`, `period` and
`halflife` as keywords, with Cyclical's defaults. `cycle` holds the cycle behind each row; `matrix`
and `copula` tie the diffusion shocks across paths, and the jumps and cycles stay independent.

```python
import synthetica as sth

model = sth.CyclicalMerton(12 * 252, 3, mu=0.05, sigma=0.12, lmbda=1, jump_mu=-0.1, var=0.03**2,
                           amplitude=0.2, period=4.0, halflife=4.0, seed=8)
prices, cycle = model.transform(), model.cycle
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-merton-dark.svg">
  <img alt="Two stacked panels over twelve years: three cyclical Merton price paths with their jumps marked as dots, about one a year each, and below their cycles of about four years" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cyclical-merton-light.svg" width="100%">
</picture>

Each path has its own cycle (below) and about one jump a year (11, 11 and 10 in 12 years, dots),
each about −10%. Drawn with `model.transform().sth.paths(model=model)`.
**Tested:** `test_combined_models` checks that `CyclicalMerton / Merton` equals
`Cyclical / GeometricBrownianMotion` path by path with one seed.

<a name="ou"></a>

### Ornstein–Uhlenbeck · `MeanReverting`

A level pulled back to μ at speed κ: the further it strays, the harder the pull. Its values are
Gaussian and can go negative. Use it for spreads, a basis or any quantity that reverts to a known
level. It is also available as `sth.OrnsteinUhlenbeck` and `sth.CAR`.

```math
dX_t = \kappa\,(\mu - X_t)\,dt + \sigma\, dW_t
```

What the code does each step (exact, Δ = `delta`, $`\varepsilon_k \sim N(0, 1)`$, $`X_0`$ = `start_value`):

```math
X_k = \mu + (X_{k-1} - \mu)\,e^{-\kappa\Delta} + \sigma\sqrt{\frac{-\operatorname{expm1}(-2\kappa\Delta)}{2\kappa}}\;\varepsilon_k
```

The step is the exact transition of the SDE, so any Δ gives the right distribution. The shock's
scale is computed with `expm1`, which keeps a small κΔ exact, and κ = 0 gives the random walk
X_k = X_{k−1} + σ√Δ ε_k. The half-life, the time for the expected gap to μ to halve, is ln 2/κ
years: the default κ = 6 gives 0.116 years, about 29 trading days. The output starts one step
after `start_value`.

| Parameter | Meaning | Default |
|---|---|---|
| `mean` | must be `0` (anything else raises): `mu` sets the level | `0` |
| `delta` | time step Δ (years) | `1/252` |
| `sigma` | volatility of the shocks (per √year) | `0.125` |
| `start_value` | X₀, the level before the first step | `0.5` |
| `kappa` | speed of reversion (per year); half-life ln 2/κ | `6.0` |
| `mu` | long-run level | `0.5` |

```python
import numpy as np
import synthetica as sth

kappa = np.log(2) / (20 / 252)  # a half-life of 20 trading days
levels = sth.MeanReverting(120, 300, sigma=0.2, start_value=1.0, kappa=kappa, mu=0.5, seed=1).transform()
expected = 0.5 + (1.0 - 0.5) * np.exp(-kappa * np.arange(1, 121) / 252)  # mu + (x0 - mu) e^(-kappa t)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ou-dark.svg">
  <img alt="A band of 300 mean-reverting paths over 120 trading days, all starting at 1.0 and closing on mu = 0.5 along the expected path" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ou-light.svg" width="100%">
</picture>

300 paths start at 1.0; their mean follows the expected path μ + (x₀ − μ)e^(−κt), closing half the
gap to μ = 0.5 every 20 trading days (0.752 after 20 days, against 0.75), and after 120 days the
band holds 0.42 to 0.58. Drawn with `levels.sth.fan(mean=expected)`.
**Tested:** with a half-life of h steps the lag-1 coefficient is 2^(−1/h) and the variance after
T is σ²(1 − e^(−2κT))/(2κ); κ = 0 adds the white noise exactly, and a non-zero `mean` raises.

<a name="cir"></a>

### Cox–Ingersoll–Ross · `CIR`

A mean-reverting rate whose noise scales with √r, so the noise shrinks as the rate nears zero and
the rate stays non-negative. Use it for short rates, credit intensities or variances (it is the
variance process inside Heston).

```math
dr_t = \kappa\,(\mu - r_t)\,dt + \sigma\sqrt{r_t}\, dW_t
```

What the code does each step (Euler with full truncation, Lord et al. 2010, Δ = `delta`, $`x^+ = \max(x, 0)`$, $`\varepsilon_k \sim N(0, 1)`$):

```math
\tilde r_k = \tilde r_{k-1} + \kappa\,\big(\mu - \tilde r_{k-1}^{+}\big)\,\Delta + \sigma\sqrt{\tilde r_{k-1}^{+}}\,\sqrt{\Delta}\;\varepsilon_k, \qquad r_k = \tilde r_k^{+}
```

The internal state r̃ can dip below zero; the drift and the square root use its positive part,
and the output is the positive part, so a rate is never negative. The Feller condition
2κμ ≥ σ² keeps the exact process away from zero; when it fails the rate touches zero, which the
scheme handles by leaving an atom at zero that the exact process does not have (about 2% of the
values at one year with the chart's parameters, fewer with smaller steps): code that takes log(r)
or divides by r must allow for zeros. The defaults satisfy it (2κμ = 6 against σ² ≈ 0.016). The state starts at
r̃₀ = `start_value`, and the output starts one step later.

| Parameter | Meaning | Default |
|---|---|---|
| `mean` | must be `0` (anything else raises): `mu` sets the level | `0` |
| `delta` | time step Δ (years) | `1/252` |
| `sigma` | volatility; a step's shock is σ√(r⁺Δ) ε | `0.125` |
| `start_value` | r₀, the rate before the first step | `0.5` |
| `kappa` | speed of reversion (per year) | `6.0` |
| `mu` | long-run rate | `0.5` |

```python
import synthetica as sth

# Feller violated: 2 * 0.8 * 0.03 = 0.048 < 0.3**2 = 0.09
rates = sth.CIR(5 * 252, 500, start_value=0.05, mu=0.03, kappa=0.8, sigma=0.3, seed=1).transform()
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cir-dark.svg">
  <img alt="A band of 500 CIR rate paths over 5 years with the Feller condition violated: the lower edge of the 5 to 95 percent band sits at zero, and the exact mean decays from 5% to 3% above the median" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cir-light.svg" width="100%">
</picture>

Over 500 paths the mean decays from 5% to 3% as μ + (r₀ − μ)e^(−κt), and the band's lower edge sits
at zero: 85% of the paths touch zero but none goes below (the time at zero comes from the scheme;
the exact process only touches zero). Drawn with `rates.sth.fan(mean=...)`.
**Tested:** with Feller violated (r₀ = 0, μ = 0.02, κ = 0.5, σ = 0.3) every rate is ≥ 0 and the
one-year mean and variance match the exact CIR moments; a non-zero `mean` raises.

<a name="ar"></a>

### Autoregressive · `AutoRegressive`

An autoregressive process of any order: each value is a weighted sum of the previous ones plus
Gaussian noise, and the length of the `ar` list sets the order. Use it for stationary signals with
short memory, or to check that a model recovers known lag coefficients. `sth.AR` is an alias.

```math
x_t = c + \sum_{j=1}^{p} a_j\, x_{t-j} + \varepsilon_t, \qquad \varepsilon_t \sim N(0, s^2)
```

What the code does each step (exact recursion from zeros, Δ = `delta`):

```math
x_t = \sum_{j=1}^{p} a_j\, x_{t-j} + \varepsilon_t, \qquad \varepsilon_t \sim N\big(\text{mean},\ \sigma^2 \Delta\big), \qquad x_0 = x_{-1} = \dots = x_{1-p} = 0
```

| Parameter | Meaning | Default |
|---|---|---|
| `ar` | coefficients a₁ … aₚ, as a list; its length is the order p. Not checked: pass a stationary set (for an AR(2): `ar[1] > -1`, `ar[0] + ar[1] < 1`, `ar[1] - ar[0] < 1`) or the paths explode | `None` → `[0.8]` |
| `mean` | noise mean, which acts as the intercept c: a stationary path settles at mean / (1 − sum of `ar`), not at `mean` | `0` |
| `sigma` | noise scale: each step's noise has standard deviation σ√Δ | `0.125` |
| `delta` | time step; it only scales the noise | `1/252` |

```python
import synthetica as sth

x = sth.AutoRegressive(5000, ar=[1.2, -0.7], seed=1).transform()
acf = [x.autocorr(k) for k in range(1, 16)]  # sample ACF, lags 1-15
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ar-dark.svg">
  <img alt="300 steps of an AR(2) signal with ar = [1.2, -0.7], swinging up and down in irregular cycles of about eight steps" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ar-light.svg" width="100%">
</picture>

This AR(2) has complex roots, so the signal swings in irregular cycles of about 8 steps: its
autocorrelation is the damped wave of the Yule–Walker values ρ₁ = a₁ / (1 − a₂),
ρₖ = a₁ρₖ₋₁ + a₂ρₖ₋₂. Drawn with `x.iloc[:300].sth.paths()`, its first 300 steps.
**Tested:** least squares on the two lags of 200 paths of 1,000 steps with `ar=[0.5, -0.3]` recovers both coefficients within 0.01.

<a name="narma"></a>

### NARMA · `NARMA`

A nonlinear autoregressive moving-average signal of order n, driven by uniform random inputs
([Atiya & Parlos, 2000](https://doi.org/10.1109/72.846741)). Each output depends on the last n
outputs and on the product of the newest input and the one n − 1 steps before it, so a model must
remember n steps to predict it. It is a benchmark for sequence models (recurrent networks,
reservoir computing), not a price model.

```math
y(k+1) = a_0\, y(k) + a_1\, y(k) \sum_{i=0}^{n-1} y(k-i) + a_2\, u(k-n+1)\, u(k) + a_3, \qquad u(k) \sim U(0, 0.5)
```

What the code does each step (exact recursion; there is no Δ, the step is the time unit):

```math
u_k = \tfrac{1}{2}\, \Phi(z_k), \quad z_k \sim N(0, 1), \qquad y_{k+1} = s\Big(a_0\, y_k + a_1\, y_k \sum_{i=0}^{n-1} y_{k-i} + a_2\, u_{k-n+1}\, u_k + a_3\Big)
```

The first n rows, y₀ … yₙ₋₁, are history set to `start_value` and are not returned. Φ is the normal
CDF, so the inputs are uniform on (0, 0.5). `transform(matrix=...)` correlates the z's across paths
(a Gaussian copula) and `transform(copula=...)` replaces Φ(z) with the copula's draws: the inputs
become dependent across paths, and each path is still a NARMA path.

`s` is set by `stabilize`. NARMA-10 has an unstable balance point near y ≈ 1.02: a run of large
inputs can push a path over it, and the path then runs to infinity (1–2% of 3,000-step paths,
about 5% of 10,000-step ones).
With `'redraw'` (s is the identity) the code reruns those paths with new inputs, all of them when a
matrix or copula ties them, up to 100 times before it raises: the output is NARMA given that it
stays bounded. With `'tanh'` every step is squashed into (−1, 1) (Jaeger, 2003): it never blows
up, but it is a different system, whose mean level is about 14% lower at the default coefficients.

| Parameter | Meaning | Default |
|---|---|---|
| `start_value` | value of the n history rows before the first output | `0.5` |
| `n` | order: the number of past outputs in the sum, and n − 1 is the lag between the two inputs | `10` |
| `a` | the four coefficients [a₀, a₁, a₂, a₃] | `None` → `[0.3, 0.05, 1.5, 0.1]` |
| `stabilize` | what to do with paths that blow up: `'redraw'` their inputs or squash every step with `'tanh'` | `'redraw'` |

```python
import synthetica as sth

y = sth.NARMA(300, seed=7).transform()                         # NARMA-10
y_tanh = sth.NARMA(300, stabilize='tanh', seed=7).transform()  # bounded in (-1, 1)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/narma-dark.svg">
  <img alt="300 steps of a NARMA-10 output that hovers around 0.4 and climbs to about 0.95 near step 55" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/narma-light.svg" width="100%">
</picture>

The output hovers near 0.4; a run of large inputs around steps 35–55 lifts it to about 0.95 before it
settles back. Drawn with `y.sth.paths()`.
**Tested:** with `a=[0, 0, 1, 0]` the output is u(k − n + 1)·u(k), whose autocorrelation is 3/7 at lag n − 1 and 0 at lag n, and with n = 1 a `matrix` or `copula` passes its Kendall's τ to the outputs; 10,000-step NARMA-10 paths stay finite with `'redraw'` (alone, with a matrix, with a vine copula) and inside (−1, 1) with `'tanh'`; three coefficients, an unknown `stabilize`, and paths still infinite after 100 redraws raise.

## Dependence across paths

`transform` ties paths together in one of two ways:

- `matrix`: a correlation matrix, one row and column per path. Its Cholesky factor gives Gaussian
  dependence: correlated on average, but with no tail dependence, so extreme days become close to
  independent. Use it when a correlation is all you need.
- `copula`: any copula object with one dimension per path, such as a pyvinecopulib `Bicop`
  (2 paths) or `Vinecop` (any number); see [What `copula` accepts](https://github.com/ActurialCapital/synthetica#what-copula-accepts). Its draws become the shocks, so the paths share its dependence, tails included: a Clayton
  copula makes paths crash together (lower tail), a Gumbel copula makes them rally together
  (upper tail). Use it when joint extremes matter, for example to stress a pair or a basket.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/matrix-paths-dark.svg">
  <img alt="Three side-by-side panels of two GBM price paths over two years with the same first leg: at correlation -0.8 the second leg mirrors the first, at 0 it ignores it, at +0.8 it follows it" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/matrix-paths-light.svg" width="100%">
</picture>

With one seed, leg 1 is the same in every panel, and leg 2 is ρ times leg 1's shock plus
√(1 − ρ²) times its own: it mirrors leg 1 at ρ = −0.8, ignores it at 0 and follows it at +0.8
(daily-return correlations −0.79, −0.02 and +0.78). Drawn with `sth.plot.paths({...})`, one panel per matrix.

```python
import numpy as np
import synthetica as sth

m = np.array([[1, -0.8], [-0.8, 1]])  # one row and one column per path
legs = sth.GeometricBrownianMotion(504, 2, mu=0.08, sigma=0.25, seed=2).transform(matrix=m)
```

A matrix only sets how much the legs move together on average. A copula also sets how they move
on extreme days:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/copula-paths-dark.svg">
  <img alt="Two side-by-side panels of two GBM price paths over two years with the same Kendall tau of 0.6 and the same first leg: with a Gaussian copula the legs crash together on 13 days, with a Clayton copula on 19" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/copula-paths-light.svg" width="100%">
</picture>

Both panels have Kendall's τ = 0.6 and the same leg 1, and leg 2 comes from the same random draw
put through each dependence, so the only difference is the dependence. On average the legs move
together just as much; on their worst days they part with the matrix and fall together with
Clayton: 19 days in two years when both are in their worst 5%, against 13. Drawn with `sth.plot.crashes({...})`.
The chart fixes leg 1 and the draw by hand (`docs/save_charts.py`); with a model, each
dependence is one keyword, and each call draws its own legs:

```python
import numpy as np
import pyvinecopulib as pv
import synthetica as sth

model = sth.GeometricBrownianMotion(length=504, num_paths=2, seed=1)

rho = np.sin(np.pi * 0.6 / 2)                     # Kendall's tau 0.6 as a correlation
gaussian = model.transform(matrix=np.array([[1, rho], [rho, 1]]))

clayton = pv.Bicop(family=pv.families.clayton, parameters=np.array([[3.0]]))  # tau 0.6
crash = model.transform(copula=clayton)
```

To copy the dependence of a real pair, fit a copula to its returns and pass it as it is:

```python
fitted = pv.Bicop.from_data(pv.to_pseudo_obs(np.asarray(returns)))  # returns: real daily returns, T x 2
synthetic = sth.GeometricBrownianMotion(len(returns), 2, seed=1).transform(copula=fitted)
```

The rank view shows the same thing on 2,000 days: each dot is one day's pair of return ranks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/dependence-dark.svg">
  <img alt="Two scatter plots of the return ranks of two paths with the same Kendall tau of 0.6: with a Gaussian matrix the worst days are shared 45 times in 99, with a Clayton copula 84 times" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/dependence-light.svg" width="100%">
</picture>

Of path 1's 99 worst days (its worst 5%), 45 are also among path 2's worst with the matrix, and 84
with the Clayton copula; the best days go the other way (48 and 21). Drawn with
`sth.plot.ranks({...})`, one panel per dependence.

For more than two paths, a vine chains pair copulas: here Clayton ties legs 1 and 2, Gumbel ties
legs 2 and 3, and legs 1 and 3 are independent given leg 2 (`pv.Bicop()` is the independence
copula).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/vine-paths-dark.svg">
  <img alt="Three scatter plots of the return ranks of a three-leg vine: legs 1 and 2 share their worst days, legs 2 and 3 their best days, and legs 1 and 3 neither much" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/vine-paths-light.svg" width="100%">
</picture>

Over 2,000 days, legs 1 and 2 (Clayton) share their crashes: 77 of their 99 worst days in common,
against 20 of their best; legs 2 and 3 (Gumbel) share their rallies (73 against 38); legs 1 and 3,
tied only through leg 2, share 36 and 19. Drawn with `sth.plot.ranks({...})`, one panel per pair.

```python
gumbel = pv.Bicop(family=pv.families.gumbel, parameters=np.array([[2.5]]))  # tau 0.6
vine = pv.Vinecop.from_structure(
    structure=pv.DVineStructure(order=[1, 2, 3]),   # variable j drives path_j
    pair_copulas=[[clayton, gumbel], [pv.Bicop()]],
)
three = sth.GeometricBrownianMotion(504, 3, mu=0.08, sigma=0.25, seed=4).transform(copula=vine)
```

### What `copula` accepts

**Any object** whose `sample(n, seeds)` returns an n × num_paths array of numbers strictly between
0 and 1, one column per path. `seeds` is a list of integers that synthetica derives from `seed`:
draw from it and the output stays reproducible. synthetica imports no copula library, so you can
use any of them. pyvinecopulib's `Bicop` and `Vinecop` already have that method, as above.
Anything else needs a short wrapper, for example statsmodels' copulas (two paths, or an elliptical
copula for more) or the empirical copula of real data, which copies its dependence without fitting
any model:

```python
import numpy as np
from scipy import stats
from statsmodels.distributions.copula.api import ClaytonCopula, StudentTCopula


class Statsmodels:
    """A statsmodels copula."""

    def __init__(self, copula):
        self.copula = copula

    def sample(self, n, seeds):
        return self.copula.rvs(n, rng=np.random.default_rng(seeds))  # statsmodels < 0.15: random_state=


class Empirical:
    """The dependence of real data, with no model: resample whole days of return ranks."""

    def __init__(self, returns):
        self.u = stats.rankdata(returns, axis=0) / (len(returns) + 1)

    def sample(self, n, seeds):
        return self.u[np.random.default_rng(seeds).integers(len(self.u), size=n)]


pair = sth.GeometricBrownianMotion(504, 2, seed=1).transform(copula=Statsmodels(ClaytonCopula(theta=3)))

corr = np.array([[1, 0.7, 0.3], [0.7, 1, 0.5], [0.3, 0.5, 1]])
basket = sth.GeometricBrownianMotion(504, 3, seed=1).transform(
    copula=Statsmodels(StudentTCopula(corr=corr, df=4, k_dim=3))
)

# returns: real daily returns, T x d; the synthetic paths keep their joint ranks day by day
copied = sth.GeometricBrownianMotion(504, returns.shape[1], seed=1).transform(copula=Empirical(returns))
```

| Source | Paths | Wrapper | Dependence |
|---|---|---|---|
| pyvinecopulib `Bicop` | 2 | none | any of its families, rotations included |
| pyvinecopulib `Vinecop` | any | none | a pair copula per edge: crashes on some pairs, rallies on others |
| statsmodels | 2, or any for Gaussian and Student-t | `Statsmodels` above | Clayton, Gumbel, Frank, Gaussian, Student-t |
| real data | any | `Empirical` above | whatever the data has, with no model |

A copula that returns exactly 0 or 1 raises a `ValueError`: the inverse normal CDF would turn it
into an infinite shock, and the price into 0 or infinity.

- synthetica depends on no copula library: install the one you use (`pip install pyvinecopulib`).
- `matrix` and `copula` cannot be combined, and the copula needs one dimension per path; both
  mistakes raise a `ValueError`.
- A matrix that is not positive definite has no Cholesky factor, so synthetica replaces it with
  the nearest one that is, using `sth.nearest_positive_definite` (Higham, 1988). Check the
  correlations you get back when you pass a matrix built by hand or from patchy data.

## Cointegration

Every price model's `transform` takes `cointegrate=`: its paths become legs whose spreads, weighted
sums of the legs' log prices, revert to a level with the half-life you give. That is a planted edge,
known exactly, to test a pair or basket strategy on. With `cointegrate=np.inf` the legs come back
unchanged, and with the same seed they are the same legs: the matched null.

```math
s_{k,t} = w_k \cdot \log P_t, \qquad s_{k,t} - L_{k,t-1} = \phi_k\,(s_{k,t-1} - L_{k,t-1}) + e_{k,t}, \qquad \phi_k = 2^{-1/h_k}
```

What the code does each step: the legs close the share $`1 - \phi_k`$ of each spread's gap to its
level at the step before, so the equation holds exactly, with $`e_{k,t}`$ the spread's own shock in
the model's output. The correction uses the spreads and the level up to $`t - 1`$ only: each leg's
return changes by a term known one step ahead, so there is no look-ahead, and the legs' shocks, and
their copula, stay as the model drew them. The legs not in `fixed` share each correction in the
smallest way that moves only its own spread. The level models (`MeanReverting`, `CIR`,
`AutoRegressive`, `NARMA`) do not take `cointegrate`: their levels can be negative.

| Keyword argument | Meaning | Default |
|---|---|---|
| `cointegrate` | $`h`$, each spread's half-life in steps: one value, one per spread, one per row (a break), or one per row and spread; `np.inf` for no pull | |
| `weights` | $`w`$, one row per spread and one column per path: the weights on the log prices (`[1, -0.7]` is a pair with a hedge ratio of 0.7) | every path against the first |
| `level` | $`L`$, the level each spread reverts to: one value, one per spread, one per row (a moving level, such as a random walk), or one per row and spread | each spread's value just before its first finite half-life |
| `fixed` | paths that never move, such as a market index or an ETF | none |

After `transform`, `model.spreads` holds the spreads behind each row (`None` after a call without
`cointegrate`). The default level is where the spread stands when the pull starts, so an edge that
starts late does not first pull back to where the spread began. A `level` with one value per row,
such as a random walk, gives a spread that reverts to a level that itself wanders (partial
cointegration); the pull uses yesterday's level, so this has no look-ahead either. When a spread's
shocks have a mean $`d`$ per step (legs with different drifts, or weights that do not sum to 0), it
reverts to $`L + d/(1 - \phi)`$ instead of $`L`$.

```python
import numpy as np
import synthetica as sth

model = sth.GeometricBrownianMotion(504, 2, mu=0.08, sigma=0.25, seed=5)
prices = model.transform(cointegrate=20)     # a planted edge: a 20-day half-life
spread = model.spreads                       # the true spread behind each row
null = model.transform(cointegrate=np.inf)   # the same legs (same seed), no edge

# The edge stops after a year: a pair that breaks
broken = model.transform(cointegrate=np.r_[np.full(252, 20.0), np.full(252, np.inf)])
```

Set `seed`: with `seed=None` each call draws new legs, and the null no longer shares them.

The same maths works on any price table, such as real prices: `prices, spreads =
sth.cointegrate(legs, halflife=20)`, with `weights`, `level` and `fixed` as above.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cointegrated-dark.svg">
  <img alt="Two stacked panels over two years: two GBM legs made cointegrated with a 20-day half-life, which move together, and below their log spread, which stays within 0.23 of zero" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cointegrated-light.svg" width="100%">
</picture>

With a 20-day half-life the spread stays within 0.23 of its level, with a standard deviation of 0.085
(0.079 in theory), and the legs move together. Without the edge (`cointegrate=np.inf`, the same legs)
their spread wanders from −0.45 to 0.53 in two years, and with the edge stopping after a year it
wanders off to −0.58: the pair has broken. Drawn with
`model.transform(cointegrate=20).sth.paths(model=model)`, which adds the model's `spreads` below.

More legs work the same way. With the default weights, every path is tied to the first, so the legs
share one trend and every pair of them reverts with the same half-life:

```python
# Five legs: all 10 pairs revert with a 20-day half-life
five = sth.GeometricBrownianMotion(756, 5, seed=11).transform(cointegrate=20)

# An ETF against three of its stocks; the ETF never moves
basket = sth.GeometricBrownianMotion(756, 4, seed=2).transform(
    cointegrate=20, weights=[1, -0.5, -0.3, -0.2], fixed=[0])

# Two separate pairs on Heston legs, with their own half-lives; path 5 stays free
two = sth.Heston(756, 5, seed=3).transform(
    cointegrate=[10, 40], weights=[[1, -1, 0, 0, 0], [0, 0, 1, -1, 0]])

# A pair that reverts to a level that wanders: a random walk, one value per row
walk = np.cumsum(np.random.default_rng(0).normal(0, 0.005, 756))
partial = sth.GeometricBrownianMotion(756, 2, seed=4).transform(cointegrate=20, level=walk)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cointegrated-legs-dark.svg">
  <img alt="Two side-by-side panels over three years on the same scale: five GBM legs that wander apart from 56 to 144, and the same legs made cointegrated with a 20-day half-life, which stay together between about 80 and 125" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/cointegrated-legs-light.svg" width="100%">
</picture>

The same five legs without and with the edge: on their own they end anywhere from 56 to 144, with
pairs up to 1.00 apart in log; cointegrated, every pair stays within 0.33 and they end between 89
and 101. With different half-lives per spread, the pairs that mix two spreads still revert, but not
with one half-life. Drawn with `sth.plot.paths({...})`, one panel per call.
**Tested:** for a pair with a hedge ratio (on Heston legs), a break, an edge that starts late, a
moving level, a basket with a fixed leg and two pairs with their own half-lives, every spread is the
AR(1) above to 1e-12, and the fixed and free legs are unchanged; with the default weights all 10
pairs of 5 legs are; changing a leg or the level from row t on leaves every correction up to row t
unchanged; `cointegrate=np.inf` returns the model's own output bit for bit; `spreads` never holds
a previous call's spreads; booleans, `weights`, `level` or `fixed` without `cointegrate`, prices of
0 or infinity, a non-finite level and a 1-D shape that could mean either rows or spreads raise; and
the level models refuse it.

## OHLC bars

Every price model's `transform` also takes `ohlc=`, the share of each step's variance before the
open, and then returns open, high, low and close bars around its closes, which stay as they are.
Use it when a backtest fills at the next open, puts a stop between the low and the high, or
measures time by the range. It combines with `cointegrate`.

What the code does each step: the log price from the previous close to this one is a Brownian
bridge in the step's own variance-time. The open is the bridge at the `overnight` share of the step,
and the high and low are its exact maximum and minimum over the session, drawn on 8 slices. Each
jump lands overnight with probability `overnight`, else in the session: a step's session jumps land
together at a uniform time, and the high and low are taken on each side of them. The bridge's draws
use the model's `matrix` or `copula`, so the legs move together within the step as they do from
close to close, and come from their own stream (5) of the model's seed; those around a session jump
come from stream 8, so bars without one keep their draws.

The bridge must use each step's true variance. If it is too small, the open already holds part of
the step's move, and a strategy that fills at the open finds an edge that is not there. Measured
over 100,000 bars with `overnight=0.3` (the correlation of the overnight move with the open-to-close
move must be 0):

| Bars built from | Correlation | Overnight share |
|---|---|---|
| GBM, with σ²Δ | −0.003 | 0.30 |
| Heston, with its own `variance` | +0.002 | 0.30 |
| Heston, with a constant variance (wrong) | +0.051 | 0.28 |
| Cyclical, with the cycle's own shock | +0.005 | 0.30 |
| Cyclical, without it (wrong) | +0.236 | 0.21 |
| Merton, with its session jumps at a uniform time | +0.000 | 0.30 |
| Merton, with the jumps ignored (wrong) | +0.475 | 0.16 |

So each model gives the bridge what it knows:

| Model | Variance per step | Jumps |
|---|---|---|
| `GeometricBrownianMotion`, `Seasonal` | $`\sigma^2\Delta`$ | none |
| `Heston` | its `variance` × Δ, step by step | none |
| `Merton` | $`\sigma^2\Delta`$ | its `jumps`, overnight or at a uniform time of the session |
| `Cyclical` | $`\sigma^2\Delta + A^2(1 - \varrho^2)`$, the cycle's own shock | none |
| `Bates` and the other combined models | the engine's, plus the cycle's | the jumps' |
| with `cointegrate` | the model's: the correction is known a step ahead, so the bridge is unchanged | the model's |
| `Regimes` | each step's regime's | each step's regime's, with its copula |
| `LevyStable` | not supported: its stable steps have no variance (raises an error) | |

`ohlc` is in [0, 1): 0 opens at the previous close; US stocks have about 0.2 to 0.3. The level
models do not take it. `transform(ohlc=...)` returns one DataFrame with columns `Open`, `High`, `Low`
and `Close`, each with one column per leg (or the four alone for one path); the closes are the
model's.

```python
import numpy as np
import synthetica as sth

bates = sth.Bates(63, 2, rho=-0.7, lmbda=4, jump_mu=-0.06, var=0.03**2, seed=2)
bars = bates.transform(cointegrate=20, ohlc=0.3)   # a cointegrated Bates pair, as bars
opens = bars["Open"]                               # one column per leg
leg1 = bars.xs("path_1", axis=1, level=1)          # one leg's Open, High, Low, Close (as vectorbt's Data takes)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ohlc-dark.svg">
  <img alt="63 days of daily OHLC bars for the two legs of a cointegrated Bates pair, each bar a vertical line from low to high with the open ticked on the left and the close on the right; on 17 February leg 1 opens about 7% below its previous close, a jump that landed overnight" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/ohlc-light.svg" width="100%">
</picture>

Three months of a cointegrated Bates pair. Most opens sit near the previous close, with 30% of the
day's variance overnight; on 17 February (session 34) a jump landed overnight and leg 1 opens about
7% below its previous close. Over 100,000 bars with these settings, the overnight move does not
predict the rest of the day (correlation 0.006) and holds 29.4% of its variance. Drawn with
`bars.sth.ohlc()`.
**Tested:** for GBM, Heston, Cyclical, CyclicalHeston, Merton, CyclicalMerton and Bates (100 jumps a year),
`Regimes`, a cointegrated pair and one with a moving level,
the overnight and open-to-close moves are uncorrelated and the overnight share is `overnight`; the
squared log range matches Parkinson's $`4\ln 2`$ times the session's variance (GBM, Heston); a session jump's dip below min(open, close) and the range
match the exact law, a bridge on each side of a uniform jump time; the high
and low hold the open and close, and the closes are the model's; with a matrix, the legs' overnight
moves correlate at its ρ; with a random-walk `level` the open still does not predict the rest of the
day; and LevyStable, `ohlc=1` and `ohlc=True` raise.

## Regimes

`Regimes` switches between price models over time: a calm, a volatile and a crashing market in one
path, with the regime of every day known. Use it to test a strategy through regime shifts, or a
regime detector against the truth.

```math
\log P_t = \log P_{t-1} + r^{(k_t)}_t, \qquad P(k_t = k_{t-1}) = 1 - 1/d_{k_{t-1}}
```

What the code does: each regime's model runs over the whole horizon in the background, on the same
dates and paths, with its own seed. Each step keeps the log return $`r^{(k)}_t`$ of the regime $`k_t`$
active at that step, chained from 100, so the price never gaps at a switch, and Heston's variance
and a cycle keep running while their regime is off (Haas et al., 2004). The regimes follow a chain:
a spell in regime $`k`$ lasts a geometric number of steps with mean $`d_k`$, then moves to regime $`j`$
with probability `switch[k][j]`. So the one-step transition matrix is
$`\mathrm{diag}(1 - 1/d) + \mathrm{diag}(1/d)\,S`$, and the long-run share of time in $`k`$ is
proportional to $`\nu_k d_k`$, with $`\nu`$ the stationary law of $`S`$. The chain draws from its own
stream (6) of the seed, and each regime's model gets its seed from stream 7, so other durations
give other regimes on the same background paths.

The dependence switches with the regime: with `copula={'calm': gaussian, 'crash': clayton}` (or a
dict of matrices), the paths' shocks on a step in regime $`k`$ follow $`k`$'s copula (Rodriguez, 2007;
Okimoto, 2008); a regime left out of the dict has independent paths, and one copula or matrix
applies to every regime. The `ohlc` bars follow each step's regime too: its variance, its jumps and
its copula. `cointegrate` works on the joined prices.

| Argument | Meaning | Default |
|---|---|---|
| `models` | `{name: price model}`, all with the same `delta`; their own `length`, `num_paths`, `freq` and `seed` are not used | |
| `durations` | `{name: mean spell in steps}`, at least 1: a Markov chain. Or `{name: law}`, whose `rvs(random_state=)` gives whole steps, at least 1: a semi-Markov chain, such as regular spells | |
| `switch` | $`S`$, K × K in the order of `models` (a DataFrame by its labels): where a spell goes when it ends (zero diagonal, rows summing to 1) | any other regime, equally likely |
| `schedule` | the regime name of each step, instead of a chain (another `Regimes`' `regime` works as is) | |
| `start` | the first regime | drawn from the long-run shares |
| `shared` | one chain for every path (a market-wide regime), or one per path (independent scenarios; then no `matrix` or `copula`) | `True` |

After `transform`, `regime` holds the regime of each step (categorical; a DataFrame with one chain
per path) and `models` the models that ran, with their `variance`, `jumps` or `cycle`.
`transition` (Markov chains only), `shares` and `params` describe the chain and the models.
`regime` is the truth: a strategy must never see it.

```python
import numpy as np
import pyvinecopulib as pv
import synthetica as sth

gauss = pv.Bicop(family=pv.families.gaussian, parameters=np.array([[0.7]]))
clayton = pv.Bicop(family=pv.families.clayton, parameters=np.array([[3.0]]))
market = sth.Regimes(
    {'calm': sth.GeometricBrownianMotion(sigma=0.10, mu=0.08),
     'volatile': sth.Heston(rho=-0.7),
     'crash': sth.Merton(sigma=0.25, lmbda=25, jump_mu=-0.03, var=0.02**2, mu=-0.2)},
    durations={'calm': 250, 'volatile': 40, 'crash': 10},   # mean spell, in days
    switch=[[0, 1, 0], [0.8, 0, 0.2], [0, 1, 0]],           # calm -> volatile -> calm or crash
    length=2520, num_paths=2, seed=1,
)
bars = market.transform(copula={'calm': gauss, 'volatile': gauss, 'crash': clayton}, ohlc=0.3)
regime = market.regime                     # 1775 calm, 726 volatile and 19 crash days
heston = market.models['volatile']         # the model that ran, with its variance

# A pair that reverts with a 20-day half-life, except in a crash
pair = market.transform(cointegrate=np.where(regime == 'crash', np.inf, 20))

# A fixed stress test: calm, a 20-day crash from day 500, calm again
stress = sth.Regimes(
    {'calm': sth.GeometricBrownianMotion(sigma=0.10), 'crash': sth.Merton(sigma=0.25, lmbda=25)},
    schedule=np.repeat(['calm', 'crash', 'calm'], [500, 20, 2000]), length=2520, num_paths=2, seed=2,
)
prices = stress.transform(copula={'crash': clayton})   # independent legs, tied in the crash
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/regimes-dark.svg">
  <img alt="The example's two legs over ten years of regime-switching prices, with volatile spells shaded light grey and crash spells dark grey; the legs move together and the price never gaps at a switch" src="https://raw.githubusercontent.com/ActurialCapital/synthetica/main/docs/static/regimes-light.svg" width="100%">
</picture>

The example's market over ten years: the shaded spells are the volatile (light) and crash (dark)
regimes, and the price never gaps at a switch. Drawn with
`market.transform(copula={'calm': gauss, 'volatile': gauss, 'crash': clayton}).sth.paths(model=market)`,
which shades the model's `regime`.

Over 40,000 days of two GBM legs, Gaussian (ρ 0.7, Kendall's τ 0.494) when calm and Clayton (θ 3,
τ 0.6) under stress, the calm days fit a Gaussian copula with ρ 0.699 and the stress days a Clayton
with θ 2.96: when one leg is in its worst 5%, the other is too on 79% of stress days and 39% of
calm days. All 40,000 days together fit a survival Gumbel (τ 0.537), a family in neither regime: a
model fitted on a window that mixes regimes gets the tails wrong. Over 802 volatile spells of the
example's chain, Heston's variance entering the spell averaged 0.039 (θ = 0.04), where a restart
would give `vol0` = 0.0625 every time. Merton's jumps are independent across paths, so the crash
days' returns depend less than their copula: in the example's chain they fit a Frank copula with
τ 0.48.
**Tested:** each step is the active regime's own log return (to 1e-12) and `cointegrate=np.inf`
changes nothing; the one-step transitions match `transition` within 5 standard errors over 200,000
steps, and the time in each regime matches `shares`; a semi-Markov law gives its exact spells; a `switch` DataFrame is read by its labels; on a
random schedule the legs' Kendall's τ is the Gaussian's on calm days and Clayton's on crash days,
and 0 for a regime left out of the dict; the open's surprise has each step's regime's variance and
copula, and a regime's jumps keep the overnight share; the same seed repeats the prices and the
regimes, each regime's model has its own seed, and other durations leave its path unchanged; and
17 bad inputs raise, among them a level model, two deltas, a spell under one step, a duration law
with an infinite mean or one giving 0 or fractional steps, an unknown regime, one chain per path with a matrix or copula, and `LevyStable` with `ohlc`.

## Charts

`pip install "python-synthetica[plot]"` adds plotly charts. Every price table gets them as `.sth`, a
pandas accessor like vectorbt's `.vbt` (pandas' own `.plot` is untouched):

```python
import synthetica as sth

model = sth.Bates(756, 2, seed=2)
prices = model.transform()
prices.sth.paths()                    # one line per path
prices.sth.paths(model=model)         # and what the model kept: variance, cycle and spread panels, jump dots, regime spells
prices.sth.fan()                      # a band of the paths' 5-95% quantiles and their median (mean= adds one)
prices.sth.ranks()                    # two paths' return ranks (their copula), joint worst and best days highlighted
prices.sth.crashes()                  # the paths, with a dot on each day all of them are in their worst 5%
prices.sth.tails()                    # P(|r| > x) on a log scale, against a normal
model.transform(ohlc=0.3).sth.ohlc()  # OHLC bars
```

Each returns a plotly Figure: `.show()` it, save it with `.write_html(...)`, or serve it in Dash.
Keyword arguments go to the figure's layout (`title=...`, `height=...`); `theme="dark"` uses the dark
palette, and the plotly templates `synthetica` and `synthetica_dark` carry the same look for your
own figures. `synthetica.plot` has the same functions, which also take a dict `{title: prices}` and
draw one panel per entry, side by side: `sth.plot.paths({"ρ = −0.8": a, "ρ = 0.8": b})`. Every chart
in this README is one such call (`docs/save_charts.py`). plotly loads only when a chart is drawn.

## Reproducibility

`seed` fixes every random draw:

- The same seed gives the same values on every call and on every machine with the same versions of
  numpy (and scipy for `LevyStable`, and the copula library you use).
- numpy's global generator is never used or touched: `np.random.seed` has no effect on synthetica,
  and synthetica does not change your own `np.random` draws.
- `seed=None` draws fresh numbers, so each new model differs. One model caches its white noise in
  `model.white_noise`, so calling `transform()` on it again repeats that noise, while its stream 1
  to 8 draws (copula draws, cycles, jumps, bars, regimes, ...) are new on each call. Setting `seed`, `mean`, `delta` or
  `sigma` on the model clears the cache.
- The dates are not seeded: an integer `length` gives that many dates at `freq` (daily by default),
  ending today. Pass a `pd.DatetimeIndex` as `length` to fix them as well.
- Two models built with the same seed share the same noise. `GeometricBrownianMotion(seed=1)` and
  `MeanReverting(seed=1)` get the same white noise, so their shocks are perfectly correlated. Give
  legs that should be independent different seeds, or simulate them as paths of one model. The same
  goes for jumps and cycles: `Bates(seed=1)` has `Merton(seed=1)`'s jumps.

## Testing

```sh
uv run pytest
```

The dev dependencies (pytest, statsmodels, pyvinecopulib) come with `uv sync`. CI runs the suite on
Python 3.11 and 3.14, and once at the lowest versions pyproject allows (numpy 1.26), where
pyvinecopulib, which needs numpy 2, is left out and its copula tests skip.

| Model | What its test checks |
|---|---|
| `GeometricBrownianMotion` | Log returns have mean (μ − σ²/2)Δ and variance σ²Δ, and are normal; E[S_T] = S₀e^(μT). |
| `Heston` | E[S_T] = S₀e^(r_f T); the realised variance follows the variance process, even with ν = 1 (variance often at zero); volatility clusters. |
| `Merton` | E[S_T] = S₀e^(μT) with compensated jumps; step variance σ²Δ + λΔ(jump_mu² + var); fat tails (excess kurtosis above 10, where GBM's is 0.1). |
| `LevyStable` | Return quantiles match the stable law with scale σΔ^(1/α); with a matrix, Kendall's τ = (2/π) arcsin ρ. |
| `MeanReverting` | The lag-1 coefficient matches the half-life; variance at T is σ²(1 − e^(−2κT))/(2κ); κ = 0 is an exact random walk; no unit root; `mean` must be 0. |
| `CIR` | Mean and variance at T match the closed form with the Feller condition violated (2κμ < σ²); rates stay at or above 0; no unit root; `mean` must be 0. |
| `AutoRegressive` | Least squares on the lags recovers the coefficients. |
| `NARMA` | Inputs are wired right (autocorrelation 3/7 at lag n − 1, 0 at lag n); a matrix ties the inputs, not the outputs; paths stay finite with `'redraw'` (also with a matrix or a copula) and inside (−1, 1) with `'tanh'`; bad `a` or `stabilize`, and paths still infinite after 100 redraws, raise. |
| `Seasonal` | The mean price matches S₀e^(μt) times the seasonal factor at five dates through the cycle. |
| `Cyclical` | The cycle has standard deviation `amplitude` and autocorrelation ρᵏcos(λk); E[S_t] = S₀e^(μt); its cycle shares no random numbers with the other models (lead-lag check against Heston). |
| Combined models | Each is its engine's path times its ingredient: `Bates / Heston = Merton / GBM` path by path with one seed, and likewise for the other four; `Bates` keeps E[S_T] = S₀e^(r_f T) with 25 jumps a year; positional arguments reach their parameters in `Merton`, `Seasonal`, `Cyclical` and the combined models; `jumps` and `cycle` are exactly what they add to the GBM path. |
| Seeds (every model) | Same seed, same output; another seed, another output; numpy's global generator untouched; right type and shape for many sizes; each ingredient draws from its documented stream, and each regime's model gets its stream-7 seed. |
| Copula recovery | A Clayton (θ = 3) or Gumbel (θ = 2.5) copula fitted back from GBM returns: same family, θ within 8%. |
| Copula, own innovations | `Heston`, `LevyStable` and `NARMA` outputs carry the copula's Kendall's τ. |
| Copula column order | An uneven 3-path vine puts each pair's τ on the right paths. |
| Copula plumbing | Every model takes a copula reproducibly; `matrix` with `copula`, or a copula of the wrong dimension, raises. |
| `cointegrate` | Every spread is an exact AR(1) with φ = 2^(−1/h), driven by its own shock in the model's output (a pair with a hedge ratio, a break, a late start, a moving level, a basket with a fixed leg, two pairs with their own half-lives); with the default weights all 10 pairs of 5 legs are; the correction at t uses the spreads and the level up to t − 1; `cointegrate=np.inf` returns the model's output; `spreads` is reset on each call; bad inputs raise (booleans, prices of 0 or infinity, a non-finite level, an ambiguous 1-D shape, positional use); the level models refuse it; every price model's `transform` shows it, `ohlc` and the rest keyword-only in its signature and help. |
| `ohlc` | The overnight move does not predict the open-to-close move and holds the `ohlc` share (GBM, Heston, Heston from 50, Cyclical, CyclicalHeston, Merton, CyclicalMerton, Bates, `Regimes` of combined models, a cointegrated pair, a moving level); Parkinson's range matches the session's variance; a session jump's dip below min(open, close) and the range match the exact law, a bridge on each side of a uniform jump time; high and low hold open and close; with a matrix the legs' overnight moves correlate at ρ; LevyStable, `ohlc=1` and booleans are refused. |
| `Regimes` | Each step is the active regime's own log return; the one-step transitions match `transition` within 5 SE and the time shares `shares`; a semi-Markov law gives its exact spells; `params` lists each regime's model, parameters, spell and share (no spell or share with a schedule); the legs' Kendall's τ follows each step's regime's copula (0 for a regime left out); the bars' open surprise has each regime's variance and copula, and its jumps keep the overnight share; seeds repeat, each regime's model has its own; 17 bad inputs raise. |
| Charts (`tests/test_plot.py`) | Each chart holds the data: one line per path with its colour and label, a model's variance, cycle and spread panels and its jump days, one shaded band per regime spell, the fan's quantiles, median and mean, the return ranks and their joint-tail corners, the joint crash days, the tail curve and its normal, the OHLC fields, with no weekend gaps for business-day bars; dict panels side by side for every chart, a path keeping its colour and one legend entry across panels; prices from another transform than the model's last, or one regime chain per path, raise; a `mean` Series sits on its own dates; the tail curve keeps at most 2,000 points; plotly loads on the first chart, and a reload of synthetica is quiet. |
| Noise (`tests/test_base.py`) | `matrix` keeps each path's mean and scale and sets the correlation; a matrix that is not positive definite is repaired; the white noise cache and its setters; dates pass through, and an integer `length` gives that many dates at any `freq`. |

Tolerances are about 5 standard errors of the estimate (or 5 standard deviations over seeds), so a
correct model passes for almost any seed, and each test was checked to fail on the bug it guards.

## Contributing

Issues and pull requests are welcome. The project uses [uv](https://docs.astral.sh/uv/):

```sh
uv sync                                         # the library and its dev dependencies
uv run pytest                                   # the test suite
uv run --group docs python docs/save_charts.py  # regenerate the README charts (kaleido needs Chrome)
```

A new model subclasses `BaseSynthetic` and writes `transform`; its setters clear the cached white
noise with the `callback` decorator. `SyntheticConfig` is a dataclass of the default parameters,
kept from 0.1.

## License

BSD 3-Clause. See [`LICENSE`](https://github.com/ActurialCapital/synthetica/blob/main/LICENSE).
