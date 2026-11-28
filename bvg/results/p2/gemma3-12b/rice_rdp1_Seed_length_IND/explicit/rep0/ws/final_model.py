import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model and makes predictions.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data seed lengths.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
