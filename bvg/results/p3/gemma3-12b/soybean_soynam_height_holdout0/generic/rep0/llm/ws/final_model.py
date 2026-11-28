
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts on the new data.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Phenotype data for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predicted phenotype values for the new data.
    """
    model = Ridge(alpha=1.0)  # Add regularization
    model.fit(X_train, y_train)
    return model.predict(X_new)
