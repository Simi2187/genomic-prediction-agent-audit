
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype vector (height) for training individuals.
    X_new   : np.ndarray, shape (m_samples, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    predictions : np.ndarray, shape (m_samples,)
        Predicted height values for X_new.
    """
    model = Ridge(alpha=1.0, fit_intercept=True, solver='auto')
    model.fit(X_train, y_train)
    return model.predict(X_new)
