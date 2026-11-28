
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train and predicts
    phenotype values for X_new.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (phenotypes).
        X_new (numpy.ndarray): New data (genotypes) to predict for.

    Returns:
        numpy.ndarray: Predicted phenotype values for X_new.
    """
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
