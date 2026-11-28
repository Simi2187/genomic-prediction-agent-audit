import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \"\"\"Fit a Ridge Regression model on the training data and predict on new data.

    Parameters:
    X_train (numpy array): Training genotypes, shape (n_samples, n_features)
    y_train (numpy array): Training phenotypes, shape (n_samples,)
    X_new (numpy array): New genotypes to predict, shape (n_new_samples, n_features)

    Returns:
    numpy array: Predicted phenotypes for the new genotypes, shape (n_new_samples,)
    \"\"\"\
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)  # Don't center columns to preserve allele frequencies
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit the Ridge Regression model with a conservative alpha parameter
    model = Ridge(alpha=100.0)
    model.fit(X_train_scaled, y_train)

    # Predict on new data
    y_pred = model.predict(X_new_scaled)

    return y_pred
