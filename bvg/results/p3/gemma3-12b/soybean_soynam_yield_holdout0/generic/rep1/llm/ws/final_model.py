import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data yield values.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predicted yield values for the new data.
    """
    model = Ridge(alpha=0.1)  # Regularization to prevent overfitting
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions