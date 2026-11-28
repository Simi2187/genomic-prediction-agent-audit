import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    Fits a constant prediction model and predicts for new data.

    Args:
        X_train (numpy array): Training data (not used in this constant model).
        y_train (numpy array): Training labels (used to calculate the constant prediction).
        X_new (numpy array): New data to predict for.

    Returns:
        numpy array: Predictions for the new data.
    """
    constant_prediction = np.mean(y_train)
    return np.full(X_new.shape[0], constant_prediction)
