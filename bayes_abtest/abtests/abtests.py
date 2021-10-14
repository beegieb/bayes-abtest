from bayes_abtest import scoring, models


def _generic_abtest_summary(base_model, xs, ns, prior=None, n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    This function returns an AB Test summary for a generic AB test type

    An AB Test is encoded by the base_model that is used. For instance, a proportion
    test is the outcome of using a BetaBinomial base model.

    params:
      base_model: a model from bayes_abtest.models
      xs: an array of sufficient statistics for the test (determined by the base_model used).
          the i'th value of the array corresponds to the sufficient statistic of the i'th variant
      ns: an array of the number of observations in each group
          the i'th value of the array corresponds to the number of observations in the i'th variant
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

    return summary_statistics


def prop_test(n_success, n, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant proportion test

    Use this when you want to compare the average proportion between multiple groups

    params:
      n_success: an array of the number of success events for each variant.
          the i'th value of the array corresponds to the number of 'success' events for the i'th variant
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of observations in the i'th variant
      prior: a 2-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.BetaBinomialModel
    return _generic_abtest_summary(base_model, n_success, n, prior, n_mcmc_samples, conf_interval, control_index)


def count_test(counts, n, prior=(1, 1), n_mcmc_samples=200000, conf_interval=0.95, control_index=None):
    """
    Returns a summary of a multi-variant count test

    Use this when you want to compare average counts across each variant

    params:
      counts: an array of the total number of counted events for each variant.
          the i'th value of the array corresponds to the total count of events for the i'th variant
      n: an array of the number of observations in each group
         the i'th value of the array corresponds to the number of observations in the i'th variant
      prior: a 2-tuple for the prior to use in each variant. The same prior is used for all variants.
      n_mcmc_samples: the number of MCMC samples to draw when calculating scores
      conf_interval: the size of the interval region of each variant
    """

    base_model = models.GammaPoissonModel
    return _generic_abtest_summary(base_model, counts, n, prior, n_mcmc_samples, conf_interval, control_index)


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