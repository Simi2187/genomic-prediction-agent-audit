
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training targets (plant height).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for the new data.
    """
    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge regression model
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    predictions = ridge.predict(X_new_scaled)
    return predictions
