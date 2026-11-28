
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy.ndarray): Genotypes of the training samples.
        y_train (numpy.ndarray): Yield values for the training samples.
        X_new (numpy.ndarray): Genotypes of the new samples to predict.

    Returns:
        numpy.ndarray: Predicted yield values for the new samples.
    """
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
