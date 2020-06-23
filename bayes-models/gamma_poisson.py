from scipy import stats, optimize

def negative_binomial_log_liklihood(params, x, nx):
    a0, b0 = params
    p = 1 / (1 + b0)
    
    d = stats.nbinom(a0, 1 - p)
    
    return -(nx * d.logpmf(x)).sum()

class GammaPoissonModel(object):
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
    
    def sample_posterior_predictive(self, n_samples):
        """
        Returns n_samples drawn from our posterior predictive distribution
        """
        return self.data_model_.rvs(shape)
    
    def sample_posterior(self, n_samples):
        """
        Returns n_samples drawn from our posterior distribution
        """
        return self.rate_model_.rvs(shape)
    
    def update(self, x, nx=None):
        """
        Update posterior given we've observed a count of x[i], nx[i] times
        
        If nx is None, we assume xn = 1 for all x

        x: int >= 0 or array[int] >= 0, represents the count observed or sum of counts observed
        nx: None or int > 0 or array[int] > 0, represents the total number of times we've seen a count of x 
            or the total number of counts observed if x is the sum of counts
        
        NOTE: The update method treats the current parameters as the priors in the update. This means you can call
              update in an online method as data streams in. This comes at the cost that the user must re-initialise
              the model, or reset the prior if you want to update a fresh model on new data
        """
        
        x = np.array(x)
        
        if nx is None:
            nxs = 1
            sum_nx = len(x)
            sum_x = np.sum(x)
        else:
            sum_nx = np.sum(nx)
            sum_x = np.sum(x * nx)
            
        shape = self.a0 + sum_x
        rate = self.b0 + sum_nx
        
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
