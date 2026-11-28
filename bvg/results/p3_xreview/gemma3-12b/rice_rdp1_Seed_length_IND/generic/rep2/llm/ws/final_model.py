
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (phenotypes).
        X_new (numpy array): New data (genotypes) to make predictions on.

    Returns:
        numpy array: Predictions for the new data.
    """
    # Load model parameters
    coefficients = np.load("final_model_coefficients.npy")
    intercept = np.load("final_model_intercept.npy")
    alpha = np.load("final_model_alpha.npy")

    # Train model
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)

    # Make predictions
    y_pred = ridge.predict(X_new)

    return y_pred
