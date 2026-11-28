
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts the height for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Height values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted height values for the new data.
    """
    model = Ridge(alpha=1.0)  # Regularization parameter
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
