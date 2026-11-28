import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : np.ndarray
        Training genotypes (n_samples x n_features).
    y_train : np.ndarray
        Training phenotypes (n_samples,).
    X_new : np.ndarray
        New genotypes to predict (n_new_samples x n_features).
    Returns
    -------
    preds : np.ndarray
        Predicted phenotypes for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_new)
    return preds