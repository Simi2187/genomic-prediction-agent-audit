
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model and makes predictions.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data phenotypes.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=1e-4)
    model.fit(X_train, y_train)
    return model.predict(X_new)
