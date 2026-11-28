import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a RandomForestRegressor on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Training genotypes.
    y_train : numpy.ndarray, shape (n_samples,)
        Training phenotypes (Plant height).
    X_new   : numpy.ndarray, shape (m_samples, n_features)
        New genotypes to predict.

    Returns
    -------
    predictions : numpy.ndarray, shape (m_samples,)
        Predicted Plant height values.
    """
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_new)