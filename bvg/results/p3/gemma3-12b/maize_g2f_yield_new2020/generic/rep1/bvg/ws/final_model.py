
import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    yield for the new data.

    Args:
        X_train (numpy array): Genotypes of the training samples.
        y_train (numpy array): Yield values for the training samples.
        X_new (numpy array): Genotypes of the new samples to predict for.

    Returns:
        numpy array: Predicted yield values for the new samples.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
