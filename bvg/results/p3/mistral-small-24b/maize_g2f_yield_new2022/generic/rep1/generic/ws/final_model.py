
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Train a Ridge Regression model and predict on new data.

    Parameters:
    X_train (numpy array): Training genotypes
    y_train (numpy array): Training phenotypes
    X_new (numpy array): New genotypes to predict

    Returns:
    numpy array: Predicted phenotypes for the new genotypes
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
    