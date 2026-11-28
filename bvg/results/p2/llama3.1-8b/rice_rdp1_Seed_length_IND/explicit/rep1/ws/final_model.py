import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
kernel = Matern(length_scale=1.0, length_scale_bounds=(1e-5, 1e5), nu=2.5)
gpr = GaussianProcessRegressor(kernel=kernel)
def fit_predict(X_train, y_train, X_new):
    gpr.fit(X_train, y_train)
    return gpr.predict(X_new)
