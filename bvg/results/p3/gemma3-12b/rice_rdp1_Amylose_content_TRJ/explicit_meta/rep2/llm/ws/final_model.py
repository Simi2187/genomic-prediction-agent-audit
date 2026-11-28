
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """
    # Use Ridge regression with regularization
    model = Ridge(alpha=1.0)  # Regularization parameter
    model.fit(X_train, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new)

    return y_pred
