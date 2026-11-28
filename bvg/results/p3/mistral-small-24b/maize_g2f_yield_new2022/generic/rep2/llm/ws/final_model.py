
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    '''
    Train a Ridge regression model and predict yield for new genotypes.

    Parameters:
    X_train (numpy array): Training genotypes (n_samples, n_features)
    y_train (numpy array): Training yield values (n_samples,)
    X_new (numpy array): New genotypes to predict (n_samples, n_features)

    Returns:
    numpy array: Predicted yield values for X_new

    Raises:
    ValueError: If input dimensions are inconsistent
    '''

    # Input validation
    if X_train.ndim != 2 or y_train.ndim != 1:
        raise ValueError("X_train must be 2D and y_train must be 1D")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("X_train and y_train must have the same number of samples")
    if X_new.ndim != 2:
        raise ValueError("X_new must be 2D")

    # Standardize the genotype data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the Ridge regression model with optimized alpha
    ridge = Ridge(alpha=0.5)  # Optimized alpha for genomic prediction
    ridge.fit(X_train_scaled, y_train)

    # Make predictions on new data
    y_pred = ridge.predict(X_new_scaled)
    return y_pred
