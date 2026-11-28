
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \
"""
    Train a Ridge regression model on the training data and predict the yield for new genotypes.

    Parameters:
    X_train (numpy array): Training genotypes (n_samples, n_features)
    y_train (numpy array): Training yield values (n_samples,)
    X_new (numpy array): New genotypes to predict (n_samples, n_features)

    Returns:
    numpy array: Predicted yield values for the new genotypes
    \
"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = Ridge(alpha=10.0)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
