
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Yield values for the training set.
        X_new (numpy array): Genotype data for the new set.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
