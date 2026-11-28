
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    \
"""Fit a Ridge regression model with optimal alpha and predict new samples.\n"""
    Parameters:
    X_train (numpy array): Training genotype data (n_samples, n_features)
    y_train (numpy array): Training phenotype data (n_samples,)
    X_new (numpy array): New genotype data to predict (n_samples, n_features)\n"""
    Returns:
    numpy array: Predicted phenotypes for new samples (n_samples,)
    \
""""
    # Create a pipeline with standardization and Ridge regression
    pipeline = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('ridge', Ridge(alpha=100.0))
    ])

    # Fit the pipeline
    pipeline.fit(X_train, y_train)

    # Predict new samples
    return pipeline.predict(X_new)
