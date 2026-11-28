import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Random Forest model to the training data and predicts on the new data.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data phenotypes (height).
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Select the most variable SNPs
    variance = np.var(X_train, axis=0)
    num_snps_to_select = min(100, len(variance))
    top_snps_indices = np.argsort(variance)[::-1][:num_snps_to_select]

    X_train = X_train[:, top_snps_indices]
    X_new = X_new[:, top_snps_indices]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred
