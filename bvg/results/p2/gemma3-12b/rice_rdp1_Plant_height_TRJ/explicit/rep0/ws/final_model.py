import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model and makes predictions on new data.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Phenotype data for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
