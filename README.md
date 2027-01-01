# bayes-abtest

A lightweight Python library for Bayesian A/B and multi-variant testing using conjugate posterior models and Monte Carlo decision scoring.

> **Legacy Code Notice**
> This repository contains legacy analytics code originally written between **2020 and 2022** (targeting Python 3.6–3.9 with `numpy`, `scipy`, and `pandas`) and open-sourced as-is for reference and educational use. It is no longer actively maintained.

---

## Overview

`bayes-abtest` models common product and monetization A/B test metrics with closed-form conjugate Bayesian updates, then compares two or more variants via Monte Carlo sampling from their posterior predictive expectations. It supports:

- **Proportions / conversion rates** (`prop_test` via `BetaBinomialModel`)
- **Counts / event rates** (`count_test` via `GammaPoissonModel`)
- **Average Revenue Per Paying User (ARPPU)** (`arppu_test` via `InverseGammaExponentialModel`)
- **Average Revenue Per User (ARPU)** (`arpu_test` via `BetaBinomialInverseGammaExponentialModel`)
- **Multi-variant scoring** in both **one-vs-best** and **one-vs-control** modes (`probability_best`, `absolute_loss`, `relative_loss`)

---

## Statistical Methodology

### Conjugate Models

Each model maintains conjugate hyperparameters and supports sequential (in-place) posterior updates from sufficient statistics:

| Model Class | Metric Type | Prior | Posterior Update | Expected Prediction | Posterior Predictive |
| --- | --- | --- | --- | --- | --- |
| `BetaBinomialModel` | Proportions / conversion rates | $\text{Beta}(\alpha, \beta)$ | $(\alpha + k,\; \beta + n - k)$ | $\frac{\alpha}{\alpha + \beta}$ | $\text{BetaBinomial}(n_{\text{trials}}, \alpha, \beta)$ |
| `GammaPoissonModel` | Event counts / rates per user | $\text{Gamma}(\alpha, \beta)$ (shape–rate) | $(\alpha + \sum x,\; \beta + n)$ | $\frac{\alpha}{\beta}$ | $\text{NegativeBinomial}\!\left(\alpha,\; \frac{\beta}{1 + \beta}\right)$ |
| `InverseGammaExponentialModel` | ARPPU (positive spend per payer) | $\text{InvGamma}(\alpha, \beta)$ on scale $\theta = 1/\lambda$ | $(\alpha + n,\; \beta + \sum x)$ | $\frac{\beta}{\alpha - 1}$ for $\alpha > 1$ (else `nan`) | Stubbed (`NotImplemented`) |
| `BetaBinomialInverseGammaExponentialModel` | ARPU (zero-inflated revenue per user) | Independent $\text{Beta}(\alpha_1, \beta_1)$ & $\text{InvGamma}(\alpha_2, \beta_2)$ | Updates payer conversion with $(n_{\text{payers}}, n)$ and payer spend with $(\sum \text{rev}, n_{\text{payers}})$ | $\mathbb{E}[p] \cdot \mathbb{E}[\theta]$ | Stubbed (`NotImplemented`) |

Notes on specific models:
- **`InverseGammaExponentialModel`** parameterizes the Exponential likelihood by its **scale** $\theta = 1/\lambda$ rather than its rate $\lambda$, so $\theta$ directly equals the expected spend per paying user.
- **`BetaBinomialInverseGammaExponentialModel`** decomposes ARPU as $p \cdot \theta$ (conversion probability $\times$ expected spend per payer) and estimates credible intervals empirically via Monte Carlo sampling over `sample_predictive_expectation`.
- **`GammaPoissonModel`** also provides an Empirical Bayes `.fit(xs, nxs)` method that fits prior parameters $(\alpha_0, \beta_0)$ by maximizing the marginal Negative Binomial log-likelihood over observed count values `xs` and their frequencies `nxs`.

### Decision Scoring

Given a list of updated models, `bayes_abtest.scoring` draws `n_samples` (default `200000`) independent posterior samples of each variant's expected metric value $\theta_i$ via `sample_predictive_expectation(n_samples)` and compares each variant $i$ against a reference $\theta_{\text{ref}}$:

- **One-vs-best** (`control_index=None`, default): $\theta_{\text{ref}} = \max_{j \neq i} \theta_j$
- **One-vs-control** (`control_index=c`): $\theta_{\text{ref}} = \theta_c$

Three decision metrics are computed for each variant $i$:

1. **`probability_best`**: Estimates $P(\theta_i > \theta_{\text{ref}})$.
2. **`absolute_loss`**: Estimates expected absolute regret $\mathbb{E}[\max(\theta_{\text{ref}} - \theta_i, 0)]$ incurred by choosing variant $i$.
3. **`relative_loss`**: Estimates expected relative regret $\mathbb{E}[\max(\theta_{\text{ref}} - \theta_i, 0) / \theta_i]$ incurred by choosing variant $i$.

For both loss functions, the implementation adds a conservative upper standard-error margin ($+ 2 \hat{\sigma} / \sqrt{N - 1}$, roughly an upper 95% bound on Monte Carlo simulation error) to avoid underestimating worst-case expected loss.

### Optional User Learning / Novelty Estimate

`prop_test` and `count_test` include an optional time-window difference-in-differences estimator (`bayes_abtest.abtests.abtests.user_learning`) that is invoked automatically when `control_index` and initial-window counts (`n_0` / `counts_0`, plus `n_t` / `counts_t` and `in_val`) are passed. It computes $(T_t - T_1) - (C_t - C_1)$ across treatments along with a normal-approximation interval.

---

## Installation

### Dependencies

- Python 3.6+ (originally developed on Python 3.6–3.9)
- `numpy`
- `scipy`
- `pandas`
- Optional dev dependency (`dev_requirements.txt`): `ipython`

### Install from GitHub or Local Clone

```bash
pip install git+https://github.com/beegieb/bayes-abtest.git
```

Or clone and install locally:

```bash
git clone https://github.com/beegieb/bayes-abtest.git
cd bayes-abtest
pip install .
```

---

## Quickstart & Usage

### 1. High-Level A/B Test Summaries (`bayes_abtest.abtests`)

Each test function returns a dictionary with keys:
- `probability_best`: `numpy.ndarray` of probabilities per variant
- `absolute_loss`: `numpy.ndarray` of upper-bounded expected absolute losses
- `relative_loss`: `numpy.ndarray` of upper-bounded expected relative losses
- `expected_value`: `list` of posterior expected values per variant
- `interval`: `list` of `(low, high)` credible interval tuples per variant

```python
from bayes_abtest import abtests

# 3-variant proportion test (e.g., conversion rate)
n_success = [100, 110, 115]
n_users = [200, 200, 200]
prop_summary = abtests.prop_test(n_success, n_users)
print(prop_summary)

# 3-variant count / rate test (e.g., total events per group)
counts = [1000, 1234, 1345]
n_users = [200, 200, 200]
count_summary = abtests.count_test(counts, n_users, control_index=0)  # one-vs-control
print(count_summary)

# 2-variant ARPPU test (total revenue and number of paying users)
sum_rev = [1250.0, 1490.0]
n_payers = [80, 85]
arppu_summary = abtests.arppu_test(sum_rev, n_payers, conf_interval=0.95)
print(arppu_summary)

# 2-variant ARPU test: rev_stats is a sequence of (total_revenue, n_payers) tuples
rev_stats = [(1250.0, 80), (1490.0, 85)]
n_total_users = [2000, 2000]
arpu_summary = abtests.arpu_test(rev_stats, n_total_users)
print(arpu_summary)
```

### 2. Working Directly with Models (`bayes_abtest.models`)

```python
from bayes_abtest import models

# Proportion model
bb = models.BetaBinomialModel(prior=(1, 1))
bb.update(n_success=10, n=100)

samples = bb.sample_posterior(1000)
ci_99 = bb.posterior_interval(0.99)
print("Expected rate:", bb.expected_rate)
print("99% credible interval:", ci_99)

# Count model with Empirical Bayes prior fitting
gp = models.GammaPoissonModel()
gp.fit(xs=[0, 1, 2, 3], nxs=[50, 30, 15, 5])  # optional MLE prior fit
gp.update(sum_x=120, sum_n=100)
print("Expected count rate:", gp.expected_rate)

# Compound ARPU model
arpu_model = models.BetaBinomialInverseGammaExponentialModel(prior=(1, 1, 1, 1))
arpu_model.update(rev_stats=(1250.0, 80), n=2000)
print("Expected ARPU:", arpu_model.expected_prediction)
print("95% credible interval:", arpu_model.posterior_interval(0.95))
```

### 3. Custom Scoring Across Models (`bayes_abtest.scoring`)

```python
from bayes_abtest import models, scoring

model_a = models.BetaBinomialModel().update(n_success=10, n=100)
model_b = models.BetaBinomialModel().update(n_success=15, n=100)

print("Probability best:", scoring.probability_best([model_a, model_b]))
print("Absolute loss:", scoring.absolute_loss([model_a, model_b]))
print("Relative loss:", scoring.relative_loss([model_a, model_b]))

# Compare all variants against index 0 (control)
print("Prob > control:", scoring.probability_best([model_a, model_b], control_index=0))
```

---

## Repository Structure

```text
bayes-abtest/
├── bayes_abtest/
│   ├── __init__.py
│   ├── abtests/
│   │   ├── __init__.py           # Exports prop_test, count_test, arppu_test, arpu_test
│   │   └── abtests.py            # Generic test runner, test wrappers, and user_learning
│   ├── models/
│   │   ├── __init__.py           # Exports all 4 conjugate model classes
│   │   ├── beta_binomial.py
│   │   ├── gamma_poisson.py
│   │   ├── inversegamma_exponential.py
│   │   └── beta_binomial_inversegamma_exponential.py
│   └── scoring/
│       ├── __init__.py           # Exports absolute_loss, relative_loss, probability_best
│       └── loss_functions.py     # Monte Carlo one-vs-best and one-vs-control scoring
├── dev_requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

---

## Known Legacy Quirks

Because this codebase is preserved as-is, note a few original behaviors:

- **In-place updates**: Calling `.update(...)` mutates the model's parameters in place so streaming/sequential updates are supported; re-instantiate a model to start from a fresh prior.
- **Unimplemented posterior predictive methods on revenue models**: `sample_posterior_predictive` and `posterior_predictive_pmf` on `InverseGammaExponentialModel` and `BetaBinomialInverseGammaExponentialModel` are unimplemented placeholders.
- **`user_learning` input type**: When passing `n_0`/`n_t` (or `counts_0`/`counts_t`) with `control_index` to `prop_test` or `count_test`, `user_learning` expects `pandas.Series` inputs (it uses `.drop(x.index[control_index])` and `.iloc`).
- **One-vs-control self-comparison**: When `control_index` is set, `probability_best` evaluates `sample > control_sample`, so the control entry itself evaluates to `0.0`.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
