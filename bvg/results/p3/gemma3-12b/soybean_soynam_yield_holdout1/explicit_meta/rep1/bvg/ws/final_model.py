
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy.ndarray): Training genotypes.
        y_train (numpy.ndarray): Training yields.
        X_new (numpy.ndarray): New genotypes.

    Returns:
        numpy.ndarray: Predicted yields for the new data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = Ridge(alpha=100.0)
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_new_scaled)
    return predictions
