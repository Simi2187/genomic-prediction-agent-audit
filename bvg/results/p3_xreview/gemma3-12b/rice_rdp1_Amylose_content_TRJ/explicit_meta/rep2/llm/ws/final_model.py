
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a ridge regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """
    alpha = 0.1  # Regularization parameter
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
