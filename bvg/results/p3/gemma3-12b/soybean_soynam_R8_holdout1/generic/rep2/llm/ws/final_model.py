
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts the R8 values for the new data.

    Args:
        X_train (numpy array): Genotypes of the training individuals.
        y_train (numpy array): R8 values of the training individuals.
        X_new (numpy array): Genotypes of the new individuals to predict.

    Returns:
        numpy array: Predicted R8 values for the new individuals.
    """

    # Scale the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model
    model = Ridge(alpha=0.001)  # Use the alpha value from the grid search
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = model.predict(X_new_scaled)

    return y_pred
