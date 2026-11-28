import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Simple Ridge Regression model for genomic prediction.

    Args:
        X_train (numpy array): Genotype data for training set.
        y_train (numpy array): Phenotype data (yield) for training set.
        X_new (numpy array): Genotype data for new lines to predict.

    Returns:
        numpy array: Predicted yield values for new lines.
    """
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
