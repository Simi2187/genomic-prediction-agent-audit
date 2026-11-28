
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : np.ndarray, shape (n_samples,)
        Yield values for training individuals.
    X_new   : np.ndarray, shape (m_samples, n_features)
        Genotype matrix for new individuals to predict.

    Returns
    -------
    predictions : np.ndarray, shape (m_samples,)
        Predicted yield for each new individual.
    """
    alphas = [0.1, 1, 10, 100]
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model.predict(X_new)\n