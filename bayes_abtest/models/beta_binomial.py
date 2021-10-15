from scipy import stats


class BetaBinomialModel:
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
        self._beta = stats.beta(*self._params)

    @property
    def expected_rate(self):
        return self.params[0] / sum(self.params)

    @property
    def expected_prediction(self):
        return self.expected_rate

    def update(self, n_success, n):
        """
        Update Posterior given n_success over n trials. 

        n_success: int >= 0, represents the number of "success" events observed
        n: int >= 0, represents the total number trials
        """
        a, b = self.params

        n_fail = n - n_success
        self.params = (a + n_success, b + n_fail)

        return self
    
    def sample_posterior(self, n_samples):
        """
        Returns n_samples from our posterior distribution over parametrs
        """
        return self._beta.rvs(n_samples)

    def sample_predictive_expectation(self, n_samples):
        """
        Returns n_samples of the expected value of our predictive distribution 
        """
        return self.sample_posterior(n_samples)
    
    def sample_posterior_predictive(self, n_trials, n_samples):
        """
        Returns n_samples from our posterior preditive distribution over n_trials
        
        The posterior predictive distribution is a BetaBinomial distribution
        """
        a, b = self.params
        betabinom = stats.betabinom(n_trials, a, b)
        
        return betabinom.rvs(n_samples)
    
    def posterior_pdf(self, xi):
        """
        Returns the Probability Density Function of the posterior distribution for a given xi
        """
        return self._beta.pdf(xi)
    
    def posterior_logpdf(self, xi):
        """
        Returns the Logarithmic Probability Density Function of the posterior distribution for a given xi
        """
        return self._beta.logpdf(xi)
    
    def posterior_interval(self, conf=0.99):
        """
        Returns the conf% credible interval centered at the median of the posterior distribution
        
        conf: float in interval (0, 1)
        """
        return self._beta.interval(conf)

    def posterior_predictive_pmf(self, n_trials, n_success):
        """
        Returns the Probability Mass Function of the posterior predictive distribution given
        we run n_trials and observe n_success
        
        n_trials: int > 0
        n_success: array[int] > 0 or int > 0
        
        The posterior predictive distribution is a BetaBinomial distribution
        """
        a, b = self.params
        betabinom = stats.betabinom(n_trials, a, b)
        
        return betabinom.pmf(n_success)
