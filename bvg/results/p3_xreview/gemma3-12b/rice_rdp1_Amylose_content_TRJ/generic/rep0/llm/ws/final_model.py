
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet model to the training data and predicts Amylose content for new data.
    Uses default parameters (alpha=1.0, l1_ratio=0.5).

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted Amylose content values for the new data.
    """
    model = ElasticNet(alpha=1.0, l1_ratio=0.5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
