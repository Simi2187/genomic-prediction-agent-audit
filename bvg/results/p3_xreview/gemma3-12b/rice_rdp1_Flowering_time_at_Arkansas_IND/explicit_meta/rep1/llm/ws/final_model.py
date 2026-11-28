import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on X_train and y_train and predicts
    the flowering time for X_new.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Flowering time data for the training set.
        X_new (numpy array): Genotype data for the new accessions.

    Returns:
        numpy array: Predictions for the new accessions.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)