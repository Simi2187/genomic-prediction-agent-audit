
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train, then predicts
    on X_new.

    Args:
        X_train (numpy array): Training genotype data.
        y_train (numpy array): Training yield values.
        X_new (numpy array): New genotype data to predict on.

    Returns:
        numpy array: Predictions for X_new.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    if best_alpha is not None:
        model = Ridge(alpha=None)
        model.fit(X_train_scaled, y_train)
        return model.predict(X_new_scaled)
    else:
        return np.zeros_like(X_new_scaled[:, 0])
