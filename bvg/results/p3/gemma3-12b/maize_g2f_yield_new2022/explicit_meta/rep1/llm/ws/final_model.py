
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Yield values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predicted yield values for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    predictions = ridge.predict(X_new)
    return predictions
