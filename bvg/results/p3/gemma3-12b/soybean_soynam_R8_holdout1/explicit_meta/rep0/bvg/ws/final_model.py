import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import json

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train and predicts
    on X_new.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (R8 values).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for X_new.
    """

    # Select top 1000 SNPs
    snp_variance = np.var(X_train, axis=0)
    top_snps = np.argsort(snp_variance)[::-1][:1000]
    X_train_selected = X_train[:, top_snps]
    X_new_selected = X_new[:, top_snps]


    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_new_scaled = scaler.transform(X_new_selected)

    # Train Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Predict on X_new
    y_pred = model.predict(X_new_scaled)

    return y_pred
