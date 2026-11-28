import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def calculate_grm(X):
    """Calculate GRM for given data"""
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_std = scaler.fit_transform(X)
    return (X_std @ X_std.T) / X.shape[0]

def calculate_cross_grm(X_train, X_new):
    """Calculate cross-GRM between training and new data"""
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(X_train)
    return (scaler.transform(X_new) @ scaler.transform(X_train).T) / X_train.shape[0]

def fit_predict(X_train, y_train, X_new):
    """Train GBLUP model and make predictions"""
    grm_train = calculate_grm(X_train)
    grm_new = calculate_cross_grm(X_train, X_new)

    model = Ridge(alpha=1.0)
    model.fit(grm_train, y_train)
    return model.predict(grm_new)
