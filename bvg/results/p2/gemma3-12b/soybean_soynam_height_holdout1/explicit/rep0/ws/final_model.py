import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Trains a LASSO regression model on the training data and predicts
    phenotypes for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Phenotype data for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    lasso = Lasso(alpha=0.01)
    lasso.fit(X_train_scaled, y_train)

    y_pred = lasso.predict(X_new_scaled)
    return y_pred
