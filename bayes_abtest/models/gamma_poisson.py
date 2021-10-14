from scipy import stats, optimize
import numpy as np


def negative_binomial_log_liklihood(params, x, nx):
    a0, b0 = params
    p = 1 / (1 + b0)
    
    d = stats.nbinom(a0, 1 - p)
    
    return -(nx * d.logpmf(x)).sum()


class GammaPoissonModel:
    def __init__(self, prior=(1, 1)):
        self.params = prior
    
    @property
    def params(self):
        return np.array((self.a0, self.b0))
    
    @params.setter
    def params(self, new):
        self.a0, self.b0 = new
        self.rate_model_ = stats.gamma(self.a0, scale=1 / self.b0)
        self.data_model_ = stats.nbinom(self.a0, self.b0 / (1 + self.b0))
    
    def __repr__(self):
        return '{self.__class__.__name__}{params}'.format(self=self, params=np.round(self.params, 3))
    
    def logp(self, xs, nxs):
        return negative_binomial_log_liklihood(self.params, xs, nxs)
    
    def fit(self, xs, nxs):
        self.optimisation_result_ = optimize.minimize(
            negative_binomial_log_liklihood, [1, 1], (xs, nxs), 
            bounds=[(1e-5, None), (1e-5, None)]
        )
        
        self.params = self.optimisation_result_['x']
        
        return self
    
    @property
    def expected_rate(self):
        return self.a0 / self.b0
    
    @property
    def expected_prediction(self):
        return self.expected_rate
    
    def sample_posterior_predictive(self, n_samples):
        """
        Returns n_samples drawn from our posterior predictive distribution
        """
        return self.data_model_.rvs(n_samples)
    
    def sample_posterior(self, n_samples):
        """
        Returns n_samples drawn from our posterior distribution
        """
        return self.rate_model_.rvs(n_samples)

    def sample_predictive_expectation(self, n_samples):
        """
        Returns n_samples of the expected value of our predictive distribution 
        """
        return self.sample_posterior(n_samples)
    
    def update(self, sum_x, sum_n):
        """
        Update posterior given we've observed a sum of counts of sum_x from sum_n users.
        
        sum_x: int >= 0, represents the sum of counts observed
        sum_n: int > 0, represents the total number of counts observed
        
        NOTE: The update method treats the current parameters as the priors in the update. This means you can call
              update in an online method as data streams in. This comes at the cost that the user must re-initialise
              the model, or reset the prior if you want to update a fresh model on new data
        """    
        shape = self.a0 + sum_x
        rate = self.b0 + sum_n
        
        self.params = (shape, rate)
        return self
    
    def posterior_predictive_pmf(self, x):
        """
        Returns the pmf (Probability Mass Function) of the posterior predictive distribution on x
        
        x: int >= 0 or array[int] >= 0
        """
        return self.data_model_.pmf(x)
    
    def posterior_pdf(self, rate):
        """
        Returns the pdf (Probability Density Function) of the posterior distribution on rate
        
        rate: float > 0 or array[float] > 0
        """
        return self.rate_model_.pdf(rate)
    
    def posterior_logpdf(self, rate):
        """
        Returns the pdf (Probability Density Function) of the posterior distribution on rate
        
        rate: float > 0 or array[float] > 0
        """
        return self.rate_model_.logpdf(rate)
    
    def posterior_interval(self, conf=0.99):
        """
        Returns the conf% credible interval centered at the median of the posterior distribution
        
        conf: float in interval (0, 1)
        """
        return self.rate_model_.interval(conf)
