
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train with alpha tuned via 5‑fold CV
    and predict phenotypes for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training individuals (n_samples x n_features).
    y_train : numpy.ndarray
        Yield values for training individuals.
    X_new   : numpy.ndarray
        Genotype matrix for new individuals to predict.

    Returns
    -------
    y_pred : numpy.ndarray
        Predicted yield values for X_new.
    """
    param_grid = {"alpha": np.logspace(-3, 3, 7)}
    ridge = Ridge()
    grid = GridSearchCV(ridge, param_grid, cv=5,
                        scoring="neg_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_alpha = grid.best_params_["alpha"]
    model = Ridge(alpha=best_alpha)
    model.fit(X_train, y_train)
    return model.predict(X_new)
