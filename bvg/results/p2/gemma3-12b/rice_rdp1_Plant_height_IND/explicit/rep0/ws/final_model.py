import numpy as np
from sklearn.linear_model import Ridge
import json

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model and predicts phenotypes for new data.

    Args:
        X_train (numpy.ndarray): Genotype data for training.
        y_train (numpy.ndarray): Phenotype data for training.
        X_new (numpy.ndarray): Genotype data for prediction.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    model = Ridge(alpha=1.0)  # Regularization strength
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
