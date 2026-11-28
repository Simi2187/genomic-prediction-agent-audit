import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr  # Corrected import

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and makes predictions
    on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (yields).
        X_new (numpy array): New data (genotypes).

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
