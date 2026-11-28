import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on the training data and makes predictions for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Flowering time data for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred