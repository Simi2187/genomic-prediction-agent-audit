import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model on the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Yield values for training samples.
        X_new (numpy array): Genotype data for new samples to predict.

    Returns:
        numpy array: Predicted yield values for the new samples.
    """
    alpha = 1e-6
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
