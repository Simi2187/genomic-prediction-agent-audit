
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """Train a Ridge Regression model and predict on new data.

    Parameters:
    X_train (numpy array): Training genotypes
    y_train (numpy array): Training phenotypes
    X_new (numpy array): New genotypes to predict

    Returns:
    numpy array: Predicted phenotypes for the new genotypes
    """
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train_scaled)
    return scaler.inverse_transform(model.predict(X_new).reshape(-1, 1)).flatten()
    