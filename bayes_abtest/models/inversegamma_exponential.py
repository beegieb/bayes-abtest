from scipy import stats
from numpy import nan


class InverseGammaExponentialModel:
    """
    Implementation of the Inverse Gamma Exponential Bayesian model where our predictive value
    is distributed by an exponential distribution with a scale parameter distributed by an inverse gamma
    distribution

    Note: we use an alternative paremeterisation of the exponential distribution. Rather than using the
          rate parameter, we use inverse rate, aka scale. This has the benefit that the inverse rate is 
          equal to the expected value of the exponential distribution.
    """
    def __init__(self, prior=(1, 1)):
        self.params = prior
    
    def __repr__(self):
        return "{self.__class__.__name__}{self.params}".format(self=self)
        
    @property
    def params(self):
        return self._params
    
    @params.setter
    def params(self, new):
        assert len(new) == 2
        assert new[0] > 0
        assert new[1] > 0
        
        self._params = tuple(new)
        self._invgamma = stats.invgamma(self._params[0], scale=self.params[1])

    @property
    def expected_scale(self):
        if self.params[0] > 1:
            return self.params[1] / (self.params[0] - 1)
        else:
            return nan

    @property
    def expected_rate(self):
        return 1 / self.expected_scale

    @property
    def expected_prediction(self):
        return self.expected_scale

    def update(self, sum_x, n):
        """
        Update Posterior given sum_x total value over n trials. 

        sum_x: float >= 0, represents the sum of all observed values
        n: int >= 0, represents the total number trials
        """
        alpha, beta = self.params

        self.params = (alpha + n, beta + sum_x)

        return self
    
    def sample_posterior(self, n_samples):
        """
        Returns n_samples from our posterior distribution over parametrs
        """
        return self._invgamma.rvs(n_samples)
    
    def sample_predictive_expectation(self, n_samples):
        """
        Returns n_samples of the expected value of our predictive distribution 
        """
        return self.sample_posterior(n_samples)
    
    def sample_posterior_predictive(self, n_trials, n_samples):
        """
        Returns n_samples from our posterior preditive distribution over n_trials
        
        The posterior predictive distribution is a Lomax distribution
        """
        raise NotImplemented('Not Implemented')
    
    def posterior_pdf(self, xi):
        """
        Returns the Probability Density Function of the posterior distribution for a given xi
        """
        return self._invgamma.pdf(xi)
    
    def posterior_logpdf(self, xi):
        """
        Returns the Logarithmic Probability Density Function of the posterior distribution for a given xi
        """
        return self._invgamma.logpdf(xi)
    
    def posterior_interval(self, conf=0.99):
        """
        Returns the conf% credible interval centered at the median of the posterior distribution
        
        conf: float in interval (0, 1)
        """
        return self._invgamma.interval(conf)

    def posterior_predictive_pmf(self, n_trials, n_success):
        """
        Returns the Probability Mass Function of the posterior predictive distribution given
        we run n_trials and observe n_success
        
        n_trials: int > 0
        n_success: array[int] > 0 or int > 0
        
        The posterior predictive distribution is a Lomax distribution
        """
#         a, b = self.params
#         betabinom = stats.betabinom(n_trials, a, b)
        
#         return betabinom.pmf(n_success)
        raise NotImplemented('Not Implemented')
