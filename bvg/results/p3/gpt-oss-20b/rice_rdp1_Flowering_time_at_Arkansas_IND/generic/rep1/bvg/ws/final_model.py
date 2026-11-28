
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a standardised Ridge regression model on the provided training data
    and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix (n_samples, n_features).
    y_train : numpy.ndarray
        Training phenotype vector (n_samples,).
    X_new   : numpy.ndarray
        Genotype matrix for which predictions are desired (m_samples, n_features).

    Returns
    -------
    numpy.ndarray
        Predicted flowering times for X_new.
    """
    # Standardise features
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std   = scaler.transform(X_new)

    # Fit Ridge regression
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_std, y_train)

    # Predict
    return model.predict(X_new_std)
