
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge regression model on X_train and y_train, then predicts R8 values for X_new.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): R8 values for the training set.
        X_new (numpy array): Genotype data for the new set to predict.

    Returns:
        numpy array: Predicted R8 values for X_new.
    """
    alpha = 0.001  # Regularization strength
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
