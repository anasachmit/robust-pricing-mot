import scipy.stats as stats
import numpy as np

uni1 = stats.uniform(loc=1, scale=2)

uni2 = stats.uniform(loc=0, scale=4)

gamma1 = stats.gamma(a=10.0, scale=0.1)


gamma2 = stats.gamma(a=2.0, scale=0.5)


vol1 = 0.2
vol2 = 0.4

# mu1 : faible volatilité
log1 = stats.lognorm(s=vol1, scale=np.exp(-0.5 * vol1**2))

# mu2 : forte volatilité -> Plus de variance
log2 = stats.lognorm(s=vol2, scale=np.exp(-0.5 * vol2**2))