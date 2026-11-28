
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model and predicts phenotypes for new genotypes.

    Args:
        X_train (numpy.ndarray): Genotypes of training individuals.
        y_train (numpy.ndarray): Phenotypes of training individuals.
        X_new (numpy.ndarray): Genotypes of new individuals to predict for.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new genotypes.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
