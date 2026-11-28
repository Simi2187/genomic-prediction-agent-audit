
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on the full training data and predict on X_new.
    Parameters
    ----------
    X_train : np.ndarray
        Genotype matrix for training individuals (n_samples, n_features).
    y_train : np.ndarray
        Yield vector for training individuals (n_samples,).
    X_new : np.ndarray
        Genotype matrix for new hybrids (n_samples_new, n_features).
    Returns
    -------
    predictions : np.ndarray
        Predicted yields for new hybrids.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
