
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr  # Correct import for Pearson correlation

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train and predicts
    on X_new.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (R8 values).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for X_new.
    """

    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train Ridge Regression model
    model = Ridge(alpha=0.1)
    model.fit(X_train_scaled, y_train)

    # Predict on X_new
    y_pred = model.predict(X_new_scaled)

    return y_pred
