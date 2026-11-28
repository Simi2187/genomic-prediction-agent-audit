
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on (X_train, y_train) and predict for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes.
    y_train : numpy.ndarray
        Training phenotypes.
    X_new   : numpy.ndarray
        New genotypes to predict.
    Returns
    -------
    preds : numpy.ndarray
        Predicted flowering times.
    """
    # Standardize features
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    # Ridge regression with cross‑validated alpha
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 7), scoring="neg_mean_squared_error", cv=5)
    ridge.fit(X_train_std, y_train)

    return ridge.predict(X_new_std)
