import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet regression model on the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotypes of the training individuals.
        y_train (numpy array): Yield values for the training individuals.
        X_new (numpy array): Genotypes of the new individuals.

    Returns:
        numpy array: Predicted yield values for the new individuals.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = ElasticNet(alpha=1.0, l1_ratio=0.5)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_new_scaled)
    return y_pred
