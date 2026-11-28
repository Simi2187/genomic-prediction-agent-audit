
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on the training data and predicts the height for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Height values for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted height values for new samples.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
