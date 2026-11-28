import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model and predicts Amylose content for new data.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (Amylose content).
        X_new (numpy.ndarray): New data (genotypes) to predict for.

    Returns:
        numpy.ndarray: Predicted Amylose content for X_new.
    """
    model = Ridge(alpha=0.01)
    model.fit(X_train, y_train)
    return model.predict(X_new)
