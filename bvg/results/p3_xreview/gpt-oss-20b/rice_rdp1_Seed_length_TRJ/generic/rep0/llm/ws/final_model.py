
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the training data and predict on new data.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix of shape (n_samples, n_features).
    y_train : numpy.ndarray
        Phenotype vector of shape (n_samples,).
    X_new   : numpy.ndarray
        New genotype matrix to predict, same shape as X_train.

    Returns
    -------
    predictions : numpy.ndarray
        Predicted phenotype values for X_new.
    """
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_std, y_train)

    return model.predict(X_new_std)
