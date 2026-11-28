
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    \
"""
    Train a Random Forest regressor on the training data and predict the yield for new genotypes.

    Parameters:
    X_train (numpy array): Training genotypes (n_samples, n_features)
    y_train (numpy array): Training yield values (n_samples,)
    X_new (numpy array): New genotypes to predict (n_samples, n_features)

    Returns:
    numpy array: Predicted yield values for the new genotypes
    \
"""
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
