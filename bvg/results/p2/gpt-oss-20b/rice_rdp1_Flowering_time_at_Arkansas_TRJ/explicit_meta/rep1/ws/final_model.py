
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a genomic prediction model on X_train, y_train and predict on X_new.
    X_train, X_new: numpy arrays of shape (n_samples, n_features)
    y_train: numpy array of shape (n_samples,)
    Returns: numpy array of predictions for X_new
    """
    model = make_pipeline(StandardScaler(with_mean=False), RandomForestRegressor(
        n_estimators=200, max_depth=None, n_jobs=-1, random_state=42))
    model.fit(X_train, y_train)
    return model.predict(X_new)
