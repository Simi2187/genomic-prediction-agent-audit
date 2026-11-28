
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Yield values for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predicted yield values for X_new.
    """
    ridge = Ridge(alpha=1.0)  # Regularization strength
    # Note: The matrix may be ill-conditioned, potentially affecting stability.
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_new)
    return y_pred
