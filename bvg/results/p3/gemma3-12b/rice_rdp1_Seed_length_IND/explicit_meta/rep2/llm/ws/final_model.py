
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts the seed length for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Seed length values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted seed length values for the new data.
    """
    ridge = Ridge(alpha=0.1)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_new)
    return y_pred
