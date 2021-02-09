# Bayesian AB Testing

Provides Bayesian Network models for various data distributions that come up in A/B testing settings. 

Additionally, we provide helper functions to evaluate differences between two or more groups. 

### Usage

#### Install

`pip install git+ssh://git@github.com/beegieb/bayes-abtest.git`

or 

```
git clone git@github.com:beegieb/bayes-abtest.git
cd bayes-abtest && pip install .
```

#### Example Using AB Test Summaries
```
from bayes_abtest import abtests

# For a 3-variant proportion test
n_success = [100, 110, 115]
n = [200, 200, 200]

summary = abtests.prop_test(n_success, n)
print(summary)

# For a 3-variant count test
counts = [1000, 1234, 1345]
n = [200, 200, 200]

summary = abtests.count_test(counts, n)
print(summary)
```

#### Example Using Models
```
from bayes_abtest import models
import matplotlib.pyplot as plt

model = models.BetaBinomialModel()
model = model.update(n_success=10, n=100)

## sample posteriors
samp = model.sample_posterior(1000)
plt.hist(samp)

## get 99% credible interval
interval model.posterior_interval(0.99)
print(interval)
```

#### Example Using Scoring
```
from bayes_abtest import models, scoring

model_1 = models.BetaBinomialModel()
model_1 = model_1.update(n_success=10, n=100)

model_2 = models.BetaBinomialModel()
model_2 = model_2.update(n_success=15, n=100)

print(f'Probability Best: {scoring.probability_best([model_1, model_2])}')
```

### Currently Implemented:

#### Bayesian Models
- BinomialBetaModel (For proportion tests)
- PoissonGamma (For count tests)

#### Scoring Functions
- Absolute One vs Best Loss
- Relative One vs Best Loss
- Probability Best

#### AB Test Types
- Proportion Test (via `abtests.prop_test`)
- Count Test (via `abtests.count_test`)

### In Progress:

#### Bayesian Models
- InverseGammaNormalModel (For real valued tests on normal-looking data)
- InverseGammaLogNormalModel (For real valued tests with heavy tailed distributins on the positive real line)
- BetaBernoulliInverseGammaLogNormalModel (When trying to model a "Tweedie"-like distribution, one with a large mass at 0 and a heavy tailed distribution on the positive real line) 

#### Scoring Functions
- Absolute One vs Control Loss
- Relative One vs Control Loss
- Probability Beats Control

#### AB Test Types
- Difference in Proportions
- Difference in Counts / Rates
- Difference in Real Values
- Difference in Postive Real Heavy Tailed Distributions
- Difference in "Tweedie"-like Distributions
