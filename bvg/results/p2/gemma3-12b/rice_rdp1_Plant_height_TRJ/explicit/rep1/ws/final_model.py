import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data features.
        y_train (numpy array): Training data target variable.
        X_new (numpy array): New data features.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions