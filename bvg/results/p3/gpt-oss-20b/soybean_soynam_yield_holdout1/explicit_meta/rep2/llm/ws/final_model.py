import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Training genotypes.
    y_train : np.ndarray, shape (n_samples,)
        Training phenotypes (yield).
    X_new   : np.ndarray, shape (n_new, n_features)
        Genotypes to predict.

    Returns
    -------
    preds : np.ndarray, shape (n_new,)
        Predicted yield values for X_new.
    """
    model = Ridge(alpha=1.0, random_state=42, fit_intercept=True)
    model.fit(X_train, y_train)
    return model.predict(X_new)