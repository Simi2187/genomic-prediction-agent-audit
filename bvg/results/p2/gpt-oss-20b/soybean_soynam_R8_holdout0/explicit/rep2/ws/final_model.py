
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict phenotypes for X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype values (R8) for training individuals.
    X_new   : np.ndarray, shape (n_new, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    y_pred : np.ndarray, shape (n_new,)
        Predicted R8 values for X_new.
    """
    # Standardise features
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    # Ridge regression with fixed alpha
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_std, y_train)

    # Predict
    y_pred = ridge.predict(X_new_std)
    return y_pred
