import numpy as np


def _mask_single_elements_iter(n_elements):
    """
    Yields an iterator over boolean mask vectors of length n_elements
    
    the i'th element from the iterator will yield a mask vector with the i'th element removed
    """
    
    mask = np.ones(n_elements, dtype=bool)
    
    for i in range(n_elements):
        mask[i] = False
        yield mask
        mask[i] = True
    

def _draw_model_posterior_samples(models, n_samples):
    """
    return an array of dim models x n_samples of samples drawn from the model posterior distribution
    """
    return np.array([m.sample_posterior(n_samples) for m in models])


def _one_vs_best_sample_iter(models, n_samples):
    """
    return a generator that first samples n_samples from each model and then
    yield a tuple containing (ith_model_sample, max_over_other_samples)
    
    this is suitible when doing one vs best comparisons where you only care about the best
    value across all other models
    """
    n_models = len(models)
    samples = _draw_model_posterior_samples(models, n_samples)
    for i, mask in enumerate(_mask_single_elements_iter(n_models)):
        yield samples[i], samples[mask].max(0)


def _apply_one_vs_best_function_across_models(fn, models, n_samples, add_std_error=True):
    model_scores = []
    for one_v_best in _one_vs_best_sample_iter(models, n_samples):
        scores = fn(*one_v_best)
        
        expected_value = scores.mean()
        
        # We add the upper ~95% standard error bound to give an upper bound on scores taking into account
        # the measurement error on the mean. This makes sense when calculating loss functions since you want
        # a bound on your worst case. 
        if add_std_error:
            expected_value += 2 * scores.std() / np.sqrt(n_samples - 1)
            
        model_scores.append(expected_value)
    
    return np.array(model_scores)


def absolute_loss_fn(x1, x2):
    return np.maximum(x2 - x1, 0)


def absolute_loss(models, n_samples=200000):
    """
    Compute the absolute loss for each model against the rest 
    
    The ith element tells us the absolute expected loss if we incorrectly choose the ith model compared to 
    the best possible option
    
    MCMC is used for this calculation, so there will be sampling error if we draw too few samples
    """
    return _apply_one_vs_best_function_across_models(absolute_loss_fn, models, n_samples)
    

def relative_loss_fn(x1, x2):
    return np.maximum(x2 - x1, 0) / x1


def relative_loss(models, n_samples=200000):
    """
    Compute the relative loss for each model against the rest 
    
    The ith element tells us the relative expected loss if we incorrectly choose the ith model compared to 
    the best possible option
    
    MCMC is used for this calculation, so there will be sampling error if we draw too few samples
    """
    return _apply_one_vs_best_function_across_models(relative_loss_fn, models, n_samples)


def probability_best_fn(x1, x2):
    return x1 > x2


def probability_best(models, n_samples=200000):
    """
    Compute the probability that each model is the best overall for each model
    
    The ith element tells us the probability the ith model is the best overall
    
    MCMC is used for this calculation, so there will be sampling error if we draw too few samples
    """
    return _apply_one_vs_best_function_across_models(probability_best_fn, models, n_samples, add_std_error=False)
