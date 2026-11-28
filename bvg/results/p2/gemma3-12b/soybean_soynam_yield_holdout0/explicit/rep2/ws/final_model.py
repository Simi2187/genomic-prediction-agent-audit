
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts yield for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Yield values for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted yield values for new samples.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
