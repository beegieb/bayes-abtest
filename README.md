## Bayesian AB Testing

Provides Bayesian Network models for various data distributions that come up in A/B testing settings. 

Additionally, we provide helper functions to evaluate differences between two or more groups. 


### Currently Implemented:

- BinomialBetaModel (For proportion tests)
- PoissonGamma (For count tests)


### In Progress:

- InverseGammaNormalModel (For real valued tests on normal-looking data)
- InverseGammaLogNormalModel (For real valued tests with heavy tailed distributins on the positive real line)
- BetaBernoulliInverseGammaLogNormalModel (When trying to model a "tweedle" distribution, one with a large mass at 0 and a heavy tailed distribution on the positive real line) 


