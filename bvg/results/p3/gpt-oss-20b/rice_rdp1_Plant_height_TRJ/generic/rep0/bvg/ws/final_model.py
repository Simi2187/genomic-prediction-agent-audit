
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train and y_train and return predictions for X_new.
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Training genotype matrix.
    y_train : np.ndarray, shape (n_samples,)
        Training phenotype vector.
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new samples.
    Returns
    -------
    y_pred : np.ndarray, shape (n_new_samples,)
        Predicted phenotype values.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    alphas = np.logspace(-3, 3, 50)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_train_scaled, y_train)
    return ridge.predict(X_new_scaled)
