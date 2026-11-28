import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train, then predicts
    the flowering time for X_new.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (flowering time).
        X_new (numpy array): New data (genotypes) to predict for.

    Returns:
        numpy array: Predictions for X_new.
    """
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
