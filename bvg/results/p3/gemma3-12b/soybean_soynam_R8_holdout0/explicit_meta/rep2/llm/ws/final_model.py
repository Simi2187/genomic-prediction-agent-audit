
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Predicts R8 values using a Ridge Regression model.

    Args:
        X_train (numpy.ndarray): Genotype data for the training set.
        y_train (numpy.ndarray): R8 values for the training set.
        X_new (numpy.ndarray): Genotype data for the new set.

    Returns:
        numpy.ndarray: Predicted R8 values for the new set.

    Model Parameters:
        - Ridge Regression
        - alpha = 1.0
        - Uses raw 0/1/2 genotype markers without standardization.
    """
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
