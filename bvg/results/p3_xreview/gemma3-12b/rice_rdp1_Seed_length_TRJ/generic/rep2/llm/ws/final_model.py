
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model and makes predictions on new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (seed length).
        X_new (numpy array): New data (genotypes) to predict.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
