import numpy as np
from .inversegamma_exponential import InverseGammaExponentialModel
from .beta_binomial import BetaBinomialModel

class BetaBinomialInverseGammaExponentialModel:
    def __init__(self, prior=(1, 1, 1, 1)):
        self.params = prior
    
    def __repr__(self):
        return "{self.__class__.__name__}{self.params}".format(self=self)
        
    @property
    def params(self):
        return self._params
    
    @params.setter
    def params(self, new):
        assert len(new) == 4
        assert new[0] > 0
        assert new[1] > 0
        assert new[2] > 0
        assert new[3] > 0
        
        self._params = tuple(new)
        self._betabinom = BetaBinomialModel((self._params[0], self._params[1]))
        self._invgammaexpon = InverseGammaExponentialModel((self._params[2], self._params[3]))

    @property
    def expected_rate(self):
        return self._betabinom.expected_rate * self._invgammaexpon.expected_rate
    
    @property
    def expected_prediction(self):
        return self._betabinom.expected_prediction * self._invgammaexpon.expected_prediction

    def update(self, rev_stats: tuple, n: int):
        """
        Update Posterior given rev_stats over n trials. 

        rev_stats: tuple(float >= 0, int >= 0), represents sum_rev, n_payers
        n: int >= 0, represents the total number trials
        """
        sum_x, n_succ = rev_stats
        self._betabinom = self._betabinom.update(n_succ, n)
        self._invgammaexpon = self._invgammaexpon.update(sum_x, n_succ)

        self.params = tuple(list(self._betabinom.params) + list(self._invgammaexpon.params))
        return self
    
    def sample_posterior(self, n_samples):
        """
        Returns n_samples from our posterior distribution over parametrs
        """
        return np.c_[self._betabinom.sample_posterior(n_samples), self._invgammaexpon.sample_posterior(n_samples)]
    
    def sample_predictive_expectation(self, n_samples):
        """
        Returns n_samples of the expected value of our predictive distribution 
        """
        samp = self.sample_posterior(n_samples)
        
        return samp[:, 0] * samp[:, 1]
        
    def sample_posterior_predictive(self, n_samples):
        """
        Returns n_samples from our posterior preditive distribution over n_trials
        
        The posterior predictive distribution is a Tweedle-Lomax distribution
        """
        raise NotImplemented('Not Implemented')
    
    def posterior_pdf(self, xi):
        """
        Returns the Probability Density Function of the posterior distribution for a given xi
        """
        return self._betabinom.posterior_pdf(xi[0]) * self._invgammaexpon.posterior_pdf(xi[1])
    
    def posterior_logpdf(self, xi):
        """
        Returns the Logarithmic Probability Density Function of the posterior distribution for a given xi
        """
        return self._betabinom.posterior_logpdf(xi[0]) * self._invgammaexpon.posterior_logpdf(xi[1])
    
    def posterior_interval(self, conf=0.99, n_samples=100000):
        """
        Returns the conf% credible interval centered at the median of the posterior distribution
        
        conf: float in interval (0, 1)
        """
        rvs = sorted(self.sample_predictive_expectation(n_samples))
        lo, hi = (n_samples * (1 + np.array([-conf, conf])) / 2).astype(int)
        return rvs[lo], rvs[hi]

    def posterior_predictive_pmf(self, n_samples):
        """
        """
        raise NotImplemented('Not Implemented')
