from bayes_abtest import scoring, models
from scipy.stats import norm, spearmanr
import numpy as np
import pandas as pd

def user_learning(base_model, x0, xt, n, a, prior=(1, 1), conf_interval=0.95):
    """
    This function returns an estimate of the user learning of the treatment group for the metric x at the time window t along with its confidence interval.

    params:
      base_model: a model from bayes_abtest.models
      x0: an array of sufficient statistics of the first time window for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      xt: an array of sufficient statistics of the time window t for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      a: the value of the metric (x/n) in the beginning of the time window t
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of observations in the i'th variant
      priors: None or a prior to use in the base_model
              if None, the default prior is used as defined for the specific base_model,
              otherwise the prior is applied to each instance of base_model
      conf_interval: the size of the interval region of each variant
    """

    x_extend = list(x0)
    x_extend.extend(list(xt))
    n_extend = list(n)
    n_extend.extend(list(n))
    
    mmodels = [
        base_model() if prior is None else base_model(prior)
        for _ in x_extend
    ]

    updated_models = [
        m.update(xi, ni)
        for m, xi, ni in zip(mmodels, x_extend, n_extend)
    ]

    C1, T1, Ct, Tt = [m.expected_rate for m in updated_models]
    learning = (Tt-T1)-(Ct-C1)

    vC1, vT1, vCt, vTt = [m.posterior_interval(conf_interval) for m in updated_models]
    vC1, vT1, vCt, vTt = abs(np.subtract(vC1, C1)), abs(np.subtract(vT1, T1)), abs(np.subtract(vCt, Ct)), abs(np.subtract(vTt, Tt))
    sigma2 = np.mean(np.concatenate((vC1, vT1, vCt, vTt))) 
    rho, pvalue = spearmanr([C1, Ct], [T1, Tt])
    total_units = pd.DataFrame(n).sum().values[0]
    var_learning = 8*sigma2*(1-rho)/total_units

    phi=norm.ppf(1-a/2)
    interval = phi*var_learning

    return learning, interval

def _generic_abtest_summary(base_model, x0, xt, xs, ns, a, prior=None, n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    This function returns an AB Test summary for a generic AB test type

    An AB Test is encoded by the base_model that is used. For instance, a proportion
    test is the outcome of using a BetaBinomial base model.

    params:
      base_model: a model from bayes_abtest.models
      x0: an array of sufficient statistics of the first time window for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      xt: an array of sufficient statistics of the time window t for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      xs: an array of sufficient statistics for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      ns: an array of the number of observations in each group
          the i'th value of the array corresponds to the number of observations in the i'th variant
      a: the value of the metric (x/n) in the beginning of the time window t
      priors: None or a prior to use in the base_model
              if None, the default prior is used as defined for the specific base_model,
              otherwise the prior is applied to each instance of base_model
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    assert(len(xs) == len(ns))

    models = [
        base_model() if prior is None else base_model(prior)
        for _ in xs
    ]

    updated_models = [
        m.update(xi, ni)
        for m, xi, ni in zip(models, xs, ns)
    ]

    summary_statistics = {
        'probability_best': scoring.probability_best(updated_models, n_samples=n_mcmc_samples, control_index=control_index),
        'absolute_loss': scoring.absolute_loss(updated_models, n_samples=n_mcmc_samples, control_index=control_index),
        'relative_loss': scoring.relative_loss(updated_models, n_samples=n_mcmc_samples, control_index=control_index),
        'expected_value': [m.expected_rate for m in updated_models],
        'interval': [m.posterior_interval(conf_interval) for m in updated_models],
        'user_learning': user_learning(base_model, x0, xt, ns, a)
    }

    return summary_statistics


def prop_test(n_0, n_t, n_success, n, init_val, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant proportion test

    Use this when you want to compare the average proportion between multiple groups

    params:
      n_0: an array of sufficient statistics of the first time window for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      n_t: an array of sufficient statistics of the time window t for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      n_success: an array of the number of success events for each variant.
          the i'th value of the array corresponds to the number of 'success' events for the i'th variant
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of observations in the i'th variant
      init_val: the value of the metric (x/n) in the beginning of the time window t
      prior: a 2-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.BetaBinomialModel
    return _generic_abtest_summary(base_model, n_0, n_t, n_success, n, init_val, prior, n_mcmc_samples, conf_interval, control_index)


def count_test(counts_0, counts_t, counts, n, init_val, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant count test

    Use this when you want to compare average counts across each variant

    params:
      counts_0: an array of sufficient statistics of the first time window for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      counts_t: an array of sufficient statistics of the time window t for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      counts: an array of the total number of counted events for each variant.
          the i'th value of the array corresponds to the total count of events for the i'th variant
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of observations in the i'th variant
      init_val: the value of the metric (x/n) in the beginning of the time window t
      prior: a 2-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.GammaPoissonModel
    return _generic_abtest_summary(base_model, counts_0, counts_t, counts, n, init_val, prior, n_mcmc_samples, conf_interval, control_index)



if __name__ == '__main__':
    print(prop_test([10, 20, 30], [100, 200, 300]))