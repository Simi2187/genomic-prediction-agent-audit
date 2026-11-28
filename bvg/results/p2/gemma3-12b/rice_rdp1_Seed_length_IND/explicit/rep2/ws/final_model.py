
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    the seed length for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Seed length values for the training set.
        X_new (numpy array): Genotype data for the new set of accessions.

    Returns:
        numpy array: Predicted seed length values for the new set of accessions.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
