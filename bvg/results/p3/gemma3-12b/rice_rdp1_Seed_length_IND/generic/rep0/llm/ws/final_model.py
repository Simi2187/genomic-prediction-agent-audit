import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model and predicts seed length for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Seed length values for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted seed length values for new samples.
    """
    ridge = Ridge(alpha=0.001)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)