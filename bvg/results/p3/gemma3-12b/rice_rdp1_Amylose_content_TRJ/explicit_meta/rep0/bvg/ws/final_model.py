import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Random Forest regressor to the training data and predicts on the new data.

    Args:
        X_train (numpy.ndarray): Training data genotypes.
        y_train (numpy.ndarray): Training data phenotypes.
        X_new (numpy.ndarray): New data genotypes.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
