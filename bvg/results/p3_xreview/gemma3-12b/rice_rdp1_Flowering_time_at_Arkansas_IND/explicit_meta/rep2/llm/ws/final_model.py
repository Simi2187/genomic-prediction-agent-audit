import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts flowering time for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Flowering time data for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted flowering times for new samples.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions