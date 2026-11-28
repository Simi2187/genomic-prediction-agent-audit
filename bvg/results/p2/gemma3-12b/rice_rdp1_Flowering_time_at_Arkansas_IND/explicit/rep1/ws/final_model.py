
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on X_train and y_train and predicts
    flowering time for X_new.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Flowering time at Arkansas for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predicted flowering times for X_new.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
