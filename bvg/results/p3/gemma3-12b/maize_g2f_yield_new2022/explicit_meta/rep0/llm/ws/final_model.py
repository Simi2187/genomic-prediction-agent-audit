
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (yield).
        X_new (numpy array): New data (genotypes) to predict for.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=10.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
