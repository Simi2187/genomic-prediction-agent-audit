
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Marker-based ridge regression for cross-population genomic prediction.

    Marker-wise ridge learns additive marker effects that transfer across
    subpopulations, unlike relationship-matrix (GBLUP) models whose accuracy
    collapses when the target group is not represented in training.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    model = Ridge(alpha=2000.0)
    model.fit(Xtr, y_train)
    return np.asarray(model.predict(Xte)).ravel()
