
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model on the training data and predicts
    plant height for the new data.

    Args:
        X_train (numpy array): Genotypes of the training individuals.
        y_train (numpy array): Plant height values for the training individuals.
        X_new (numpy array): Genotypes of the new individuals to predict.

    Returns:
        numpy array: Predicted plant height values for the new individuals.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
