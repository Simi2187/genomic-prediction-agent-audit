import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    the target variable for the new data.

    Args:
        X_train (numpy.ndarray): Training data features.
        y_train (numpy.ndarray): Training data target variable.
        X_new (numpy.ndarray): New data features to predict.

    Returns:
        numpy.ndarray: Predicted values for the new data.
    """
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
