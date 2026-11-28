
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotypes of training individuals.
        y_train (numpy array): Yield values for training individuals.
        X_new (numpy array): Genotypes of new individuals to predict.

    Returns:
        numpy array: Predicted yield values for the new individuals.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = Ridge(alpha=0.05)
    model.fit(X_train_scaled, y_train)
    X_new_scaled = scaler.transform(X_new)
    predictions = model.predict(X_new_scaled)
    return predictions
