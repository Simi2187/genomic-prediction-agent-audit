import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet model to the training data and predicts on the new data.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data R8 phenotypes.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = ElasticNet(alpha=0.1, l1_ratio=0.5, fit_intercept=False, random_state=1, max_iter=500)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_new_scaled)
    return y_pred
