
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a RandomForestRegressor on the provided training data and predict
    amylose content for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray
        2D array of shape (n_samples, n_features) containing training genotypes.
    y_train : np.ndarray
        1D array of shape (n_samples,) containing training phenotypes.
    X_new   : np.ndarray
        2D array of shape (m_samples, n_features) containing new genotypes.

    Returns
    -------
    preds : np.ndarray
        1D array of predicted amylose content for X_new.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
