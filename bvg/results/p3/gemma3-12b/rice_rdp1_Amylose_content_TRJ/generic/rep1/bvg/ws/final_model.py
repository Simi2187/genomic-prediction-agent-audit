import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model to the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (Amylose content).
        X_new (numpy array): New data (genotypes) to make predictions on.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = Ridge(alpha=1.0)  # Regularization parameter (can be tuned)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred