from bayes_abtest import scoring, models
from scipy.stats import norm, spearmanr
import numpy as np
import pandas as pd

def user_learning(base_model, x0, xt, n, a, control_index, prior=(1, 1), conf_interval=0.95):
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
      control_index: the index of the control group on the x and n arrays
      priors: None or a prior to use in the base_model
              if None, the default prior is used as defined for the specific base_model,
              otherwise the prior is applied to each instance of base_model
      conf_interval: the size of the interval region of each variant
    """

    # get a list of the treatment metrics only
    number_of_treatments = len(x0)-1
    x0_treat = x0.drop(x0.index[control_index])
    xt_treat = xt.drop(xt.index[control_index])
    n_treat = n.drop(n.index[control_index])
    learning, interval = [], []

    for i in range(number_of_treatments):

        x_extend = [x0[control_index], x0_treat.iloc[i], xt[control_index], xt_treat.iloc[i]]
        n_extend = [n[control_index], n_treat.iloc[i], n[control_index], n_treat.iloc[i]] 
        
        models = [
            base_model() if prior is None else base_model(prior)
            for _ in x_extend
        ]

        updated_models = [
            m.update(xi, ni)
            for m, xi, ni in zip(models, x_extend, n_extend)
        ]

        C1, T1, Ct, Tt = [m.expected_rate for m in updated_models]
        learning.append((Tt-T1)-(Ct-C1))

        vC1, vT1, vCt, vTt = [m.posterior_interval(conf_interval) for m in updated_models]
        vC1, vT1, vCt, vTt = abs(np.subtract(vC1, C1)), abs(np.subtract(vT1, T1)), abs(np.subtract(vCt, Ct)), abs(np.subtract(vTt, Tt))
        sigma2 = np.mean(np.concatenate((vC1, vT1, vCt, vTt))) 
        rho, pvalue = spearmanr([C1, Ct], [T1, Tt])
        total_units = pd.DataFrame(n).sum().values[0]
        var_learning = 8*sigma2*(1-rho)/total_units

        phi=norm.ppf(1-a/2)
        interval.append(phi*var_learning)

    return learning, interval

def _generic_abtest_summary(base_model, xs, ns, prior=None, n_mcmc_samples=200000, conf_interval=0.95, control_index=None, x0=None, xt=None, a=None):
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
        'expected_value': [m.expected_prediction for m in updated_models],
        'interval': [m.posterior_interval(conf_interval) for m in updated_models],
    }

    if (control_index is not None and x0 is not None):
        summary_statistics['user_learning']=user_learning(base_model, x0, xt, ns, a, control_index)
    
    return summary_statistics


def prop_test(n_success, n, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None, n_0=None, n_t=None, in_val=None):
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
    return _generic_abtest_summary(base_model, n_success, n, prior, n_mcmc_samples, conf_interval, control_index, n_0, n_t, in_val)


def count_test( counts, n, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None, counts_0=None, counts_t=None, in_val=None):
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
    return _generic_abtest_summary(base_model, counts, n, prior, n_mcmc_samples, conf_interval, control_index, counts_0, counts_t, in_val)

def arpu_test(rev_stats, n, prior=(1, 1, 1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant revenue per paying user test

    Use this when you want to compare average revenue per paying user across each variant

    params:
      rev_stats: a dim (n_variants, 2) array of revenue statistics for each variants.
          the i'th value of the array corresponds to a tuple of (total_revenue, n_payers) for the i'th variant
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of users in the i'th variant
      prior: a 4-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.BetaBinomialInverseGammaExponentialModel
    return _generic_abtest_summary(base_model, rev_stats, n, prior, n_mcmc_samples, conf_interval, control_index)


def arppu_test(sum_rev, n_payers, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant revenue per paying user test

    Use this when you want to compare average revenue per paying user across each variant

    params:
      sum_rev: an array of the total revenue for each variant.
          the i'th value of the array corresponds to the total revenue for the i'th variant
      n_payers: an array of the number of paying users in each group
         the i'th value of the array corresponds to the number of payers in the i'th variant
      prior: a 2-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.InverseGammaExponentialModel
    return _generic_abtest_summary(base_model, sum_rev, n_payers, prior, n_mcmc_samples, conf_interval, control_index)


if __name__ == '__main__':
    print(prop_test([10, 20, 30], [100, 200, 300]))