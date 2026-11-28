
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a RandomForestRegressor on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Training genotype matrix.
    y_train : np.ndarray, shape (n_samples,)
        Training phenotypic values.
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix of new samples.
    Returns
    -------
    predictions : np.ndarray, shape (n_new_samples,)
        Predicted plant height values.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
