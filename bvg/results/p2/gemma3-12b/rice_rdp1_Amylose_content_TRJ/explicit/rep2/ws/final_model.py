import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model and makes predictions on new data.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data phenotypes.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
