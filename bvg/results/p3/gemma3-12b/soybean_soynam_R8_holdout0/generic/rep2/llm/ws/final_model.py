import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Lasso regression model to the training data and predicts R8 for the new data.

    Args:
        X_train (numpy.ndarray): Genotype data for the training set.
        y_train (numpy.ndarray): R8 values for the training set.
        X_new (numpy.ndarray): Genotype data for the new set.

    Returns:
        numpy.ndarray: Predicted R8 values for the new data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = Lasso(alpha=0.01, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_new_scaled)
    return y_pred
