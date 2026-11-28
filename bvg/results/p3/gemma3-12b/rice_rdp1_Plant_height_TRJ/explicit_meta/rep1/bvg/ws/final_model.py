
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train and predicts
    phenotypes for X_new.

    Args:
        X_train (numpy array): Training genotypes.
        y_train (numpy array): Training phenotypes.
        X_new (numpy array): Genotypes for prediction.

    Returns:
        numpy array: Predicted phenotypes for X_new.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    model = Ridge(alpha=0.1)  # Adjusted alpha value
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
