
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data features (genotypes).
        y_train (numpy array): Training data target values (yield).
        X_new (numpy array): New data features (genotypes) to make predictions on.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
