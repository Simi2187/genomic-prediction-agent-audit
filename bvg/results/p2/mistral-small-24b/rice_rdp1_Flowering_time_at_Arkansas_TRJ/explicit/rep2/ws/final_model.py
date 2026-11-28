
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    '''
    Train a Ridge Regression model on X_train, y_train and predict for X_new.

    Parameters:
    X_train (numpy.ndarray): Training genotype data of shape (n_samples, n_features).
    y_train (numpy.ndarray): Training phenotype data of shape (n_samples,).
    X_new (numpy.ndarray): New genotype data to predict of shape (n_samples, n_features).

    Returns:
    numpy.ndarray: Predicted phenotypes for X_new.
    '''
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train Ridge Regression model
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)

    # Make predictions for new data
    predictions = ridge.predict(X_new_scaled)
    return predictions
