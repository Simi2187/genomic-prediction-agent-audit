import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model on the training data and predicts Amylose content for new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted Amylose content values for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
