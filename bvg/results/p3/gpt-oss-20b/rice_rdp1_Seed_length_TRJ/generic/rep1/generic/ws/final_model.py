
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a RandomForestRegressor on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes (shape: n_samples x n_markers).
    y_train : numpy.ndarray
        Training phenotypes (shape: n_samples,).
    X_new : numpy.ndarray
        New genotypes to predict (shape: n_new_samples x n_markers).

    Returns
    -------
    predictions : numpy.ndarray
        Predicted seed length for each sample in X_new.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
