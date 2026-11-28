
import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on the training data and generates predictions for the new data.

    Args:
        X_train (numpy array): Training data features.
        y_train (numpy array): Training data target variable.
        X_new (numpy array): New data features to predict.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
