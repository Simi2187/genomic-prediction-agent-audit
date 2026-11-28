
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Define the kernel for Gaussian Process Regression
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)

    # Train a Gaussian Process Regression model
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
    gpr.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    y_pred = gpr.predict(X_new_scaled)
    return y_pred
