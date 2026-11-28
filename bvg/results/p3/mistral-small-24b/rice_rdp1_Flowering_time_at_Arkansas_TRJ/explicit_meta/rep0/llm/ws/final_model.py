
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

def standardize_robust(X, mean, std_with_epsilon):
    X_scaled = (X - mean) / std_with_epsilon
    return X_scaled

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    epsilon = 1e-8
    std_with_epsilon = np.where(std == 0, epsilon, std)
    X_train_scaled = (X_train - mean) / std_with_epsilon

    # Define the model with a radial basis function kernel
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
    model = GaussianProcessRegressor(kernel=kernel, random_state=42, alpha=1e-6)

    # Train the model
    model.fit(X_train_scaled, y_train)

    # Standardize the new data using the training statistics
    X_new_scaled = standardize_robust(X_new, mean, std_with_epsilon)

    # Make predictions
    predictions = model.predict(X_new_scaled)
    return predictions
