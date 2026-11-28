
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge regression model on the training data and predicts
    the yield for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Yield values for the training set.
        X_new (numpy array): Genotype data for the new set.

    Returns:
        numpy array: Predicted yield values for the new data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_new_scaled)

    return y_pred
