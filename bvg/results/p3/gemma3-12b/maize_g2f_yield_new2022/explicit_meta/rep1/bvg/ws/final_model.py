
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Lasso Regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Yield values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predicted yield values for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    lasso = Lasso(alpha=0.01, max_iter=1000)
    lasso.fit(X_train, y_train)
    predictions = lasso.predict(X_new)
    return predictions
