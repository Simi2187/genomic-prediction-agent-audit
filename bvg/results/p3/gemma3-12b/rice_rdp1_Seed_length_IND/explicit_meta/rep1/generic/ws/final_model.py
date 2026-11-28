
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on the training data and predicts
    seed length for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Seed length values for the training set.
        X_new (numpy array): Genotype data for the new set of accessions.

    Returns:
        numpy array: Predicted seed length values for the new accessions.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
