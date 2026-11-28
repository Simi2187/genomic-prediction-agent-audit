
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Training genotypes.
    y_train : numpy.ndarray, shape (n_samples,)
        Training phenotypes (Amylose content).
    X_new   : numpy.ndarray, shape (m_samples, n_features)
        New genotypes to predict.

    Returns
    -------
    preds : numpy.ndarray, shape (m_samples,)
        Predicted Amylose content.
    """
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
