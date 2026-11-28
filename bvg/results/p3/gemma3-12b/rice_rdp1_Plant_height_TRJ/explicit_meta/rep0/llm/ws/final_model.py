import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model to the training data and predicts
    phenotypes for the new data.

    Args:
        X_train (numpy.ndarray): Training genotypes.
        y_train (numpy.ndarray): Training phenotypes.
        X_new (numpy.ndarray): New genotypes to predict phenotypes for.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    model = Ridge(alpha=0.1)  # Regularization parameter
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred