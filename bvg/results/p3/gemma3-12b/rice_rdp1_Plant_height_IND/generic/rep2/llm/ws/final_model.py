
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training targets (plant height).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for the new data.
    """
    # Standardize the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Calculate PCA on the scaled training data
    pca = PCA(n_components=1)
    pc_scores_train = pca.fit_transform(X_train_scaled)

    # Standardize the new data using the same scaler fitted on the training data
    X_new_scaled = scaler.transform(X_new) # Use the fitted scaler

    # Transform the new data using the same PCA
    pc_scores_new = pca.transform(X_new_scaled)

    # Train a Ridge regression model
    ridge = Ridge(alpha=1.0)
    ridge.fit(pc_scores_train, y_train)

    # Make predictions on the new data
    predictions = ridge.predict(pc_scores_new)
    return predictions
