
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator

class CustomRidge(BaseEstimator):
    \
"""Custom Ridge regression estimator with fixed alpha\n"""
    def __init__(self, alpha=100.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

def fit_predict(X_train, y_train, X_new):
    \
"""Fit a Ridge regression model with optimal alpha and predict new samples.\n"""
    Parameters:
    X_train (numpy array): Training genotype data
    y_train (numpy array): Training phenotype data
    X_new (numpy array): New genotype data to predict\n"""
    Returns:
    numpy array: Predicted phenotypes for new samples
    \
""""
    # Create a pipeline with standardization and Ridge regression
    pipeline = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('ridge', CustomRidge(alpha=100.0))
    ])

    # Fit the pipeline
    pipeline.fit(X_train, y_train)

    # Predict new samples
    return pipeline.predict(X_new)
