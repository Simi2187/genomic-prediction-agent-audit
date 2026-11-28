
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model and makes predictions on new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (seed length).
        X_new (numpy array): New data (genotypes) to predict.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
