import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize new data using the same parameters as training data
    X_mean = np.load('X_mean.npy')
    X_std = np.load('X_std.npy')
    X_std[X_std == 0] = 1
    X_new = (X_new - X_mean) / X_std

    # Initialize and fit Ridge regression model
    ridge = Ridge(alpha=1.0)  # Using the best alpha found during cross-validation
    ridge.fit(X_train, y_train)

    # Predict on new data
    return ridge.predict(X_new)
