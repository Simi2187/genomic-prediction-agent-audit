
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts R8 values for new samples.

    Args:
        X_train (numpy.ndarray): Genotype data for the training set (4059 x 4312).
        y_train (numpy.ndarray): R8 values for the training set (4059,).
        X_new (numpy.ndarray): Genotype data for the new samples (n x 4312).

    Returns:
        numpy.ndarray: Predicted R8 values for the new samples (n,).
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
