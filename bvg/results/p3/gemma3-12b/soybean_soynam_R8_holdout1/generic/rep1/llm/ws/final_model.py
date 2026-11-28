
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts R8 values for new samples.

    Args:
        X_train (numpy.ndarray): Genotype data for the training set.
        y_train (numpy.ndarray): R8 values for the training set.
        X_new (numpy.ndarray): Genotype data for the new samples.

    Returns:
        numpy.ndarray: Predicted R8 values for the new samples.
    """
    # Standardize the data
    X_train_scaled = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
    X_new_scaled = (X_new - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
    y_train_scaled = (y_train - np.mean(y_train)) / np.std(y_train)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train_scaled)
    y_pred_scaled = model.predict(X_new_scaled)
    y_pred = y_pred_scaled * np.std(y_train) + np.mean(y_train)
    return y_pred
