
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Trains a RandomForestRegressor model on the training data and makes predictions
    for the new data.

    Args:
        X_train (numpy.ndarray): Training data features.
        y_train (numpy.ndarray): Training data target values.
        X_new (numpy.ndarray): New data features to predict.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """
    model = RandomForestRegressor(random_state=42, n_estimators=50, max_depth=3, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
