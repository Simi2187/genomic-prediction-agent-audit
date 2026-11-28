import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model and predicts Amylose content for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Amylose content for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted Amylose content for new samples.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred