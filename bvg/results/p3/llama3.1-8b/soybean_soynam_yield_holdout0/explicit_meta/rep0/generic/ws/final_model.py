import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
def fit_predict(X_new, X_train, y_train):
    # Reshape X_train to have shape (n_samples, n_features)
    X_train = X_train.reshape(-1, X_train.shape[-1])
    # Train a Gaussian Process Regressor model on the training data
    kernel = ConstantKernel(constant_value=1.0) * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 10.0), nu=2.5)
    model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=9, random_state=42).fit(X_train, y_train)
    # Use the model to predict yield for the new individuals
    return model.predict(X_new)
