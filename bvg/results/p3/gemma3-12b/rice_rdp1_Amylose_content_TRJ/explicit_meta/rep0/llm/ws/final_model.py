import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits an Elastic Net regressor to the training data and predicts on the new data.

    Args:
        X_train (numpy.ndarray): Training data genotypes.
        y_train (numpy.ndarray): Training data phenotypes.
        X_new (numpy.ndarray): New data genotypes.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """
    model = ElasticNet(alpha=0.1, l1_ratio=0.5)
    model.fit(X_train, y_train)
    return model.predict(X_new)
