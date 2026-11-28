
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and makes predictions
    on the new data.  While performance is expected to be generally around 0.108,
    the model may perform better for the TEJ subpopulation.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data flowering times.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
