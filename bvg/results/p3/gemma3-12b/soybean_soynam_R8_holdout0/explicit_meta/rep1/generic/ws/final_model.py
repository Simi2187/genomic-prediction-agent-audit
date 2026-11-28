import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Trains a LASSO regression model on the training data and predicts on the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Phenotype data (R8) for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """

    # Scale the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Train a LASSO Regression model
    model = Lasso(alpha=0.01, max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new)

    return y_pred
