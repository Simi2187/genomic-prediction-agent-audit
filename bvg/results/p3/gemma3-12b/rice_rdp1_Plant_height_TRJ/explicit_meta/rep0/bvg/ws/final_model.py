import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    phenotypes for the new data.

    Args:
        X_train (numpy.ndarray): Training genotypes.
        y_train (numpy.ndarray): Training phenotypes.
        X_new (numpy.ndarray): New genotypes to predict phenotypes for.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred