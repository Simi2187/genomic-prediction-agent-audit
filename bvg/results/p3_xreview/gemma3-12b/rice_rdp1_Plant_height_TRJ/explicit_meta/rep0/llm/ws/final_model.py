import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts
    phenotypes for the new data.

    Args:
        X_train (numpy.ndarray): Training genotypes.
        y_train (numpy.ndarray): Training phenotypes.
        X_new (numpy.ndarray): New genotypes to predict phenotypes for.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    model = Ridge(alpha=100)  # Use best alpha found during cross-validation
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred