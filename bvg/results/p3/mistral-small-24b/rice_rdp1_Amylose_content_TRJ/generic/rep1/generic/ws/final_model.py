
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fit a Ridge regression model and make predictions on new data.

    Parameters:
    X_train (numpy.ndarray): Training genotypes (n_samples, n_features)
    y_train (numpy.ndarray): Training phenotypes (n_samples,)
    X_new (numpy.ndarray): New genotypes to predict (n_samples, n_features)

    Returns:
    numpy.ndarray: Predicted phenotypes for X_new
    """
    # Standardize the data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
