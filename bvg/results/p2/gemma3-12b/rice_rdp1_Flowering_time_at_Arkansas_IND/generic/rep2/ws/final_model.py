
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model on the training data and predicts
    flowering time for new samples.

    Args:
        X_train (numpy array): Genotypes of training samples.
        y_train (numpy array): Flowering time at Arkansas for training samples.
        X_new (numpy array): Genotypes of new samples to predict for.

    Returns:
        numpy array: Predicted flowering times for new samples.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
