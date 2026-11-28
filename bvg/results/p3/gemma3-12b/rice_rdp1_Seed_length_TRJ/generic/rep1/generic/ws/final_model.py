import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    phenotype values for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Phenotype data for the training set.
        X_new (numpy array): Genotype data for the new samples.

    Returns:
        numpy array: Predicted phenotype values for the new samples.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_new_scaled)
    return y_pred
