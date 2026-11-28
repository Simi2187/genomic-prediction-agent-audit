import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts
    the plant height for the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (plant height).
        X_new (numpy array): New data (genotypes) to predict.

    Returns:
        numpy array: Predictions for the new data.
    """
    scaler = StandardScaler()
    model = Ridge(alpha=100.0)
    X_train_scaled = scaler.fit_transform(X_train)
    model.fit(X_train_scaled, y_train)
    X_new_scaled = scaler.transform(X_new)
    predictions = model.predict(X_new_scaled)

    return predictions