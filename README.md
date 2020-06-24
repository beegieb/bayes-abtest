## Bayesian AB Testing

Provides Bayesian Network models for various data distributions that come up in A/B testing settings. 

Additionally, we provide helper functions to evaluate differences between two or more groups. 


### Currently Implemented:

#### Bayesian Models
- BinomialBetaModel (For proportion tests)
- PoissonGamma (For count tests)

#### Scoring Functions
- Absolute One vs Best Loss
- Relative One vs Best Loss
- Probability Best

#### AB Test Types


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
