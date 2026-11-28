
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on X_train and y_train and predicts
    the height for X_new.
    """
    model = Ridge(alpha=100.0)  # Use the best alpha found during tuning
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
