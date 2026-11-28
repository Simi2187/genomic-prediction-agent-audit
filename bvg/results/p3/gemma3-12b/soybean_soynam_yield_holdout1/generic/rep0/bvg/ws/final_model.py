
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotypes of training individuals.
        y_train (numpy array): Yield values for training individuals.
        X_new (numpy array): Genotypes of new individuals to predict.

    Returns:
        numpy array: Predicted yield values for the new individuals.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
