
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction with strongly-regularized ridge (GBLUP-like).

    Markers are mean-centered using training means only. A fixed strong
    regularization (alpha=10000) is used because it generalizes best to
    genetic groups not represented in the training data (cross-population
    held-out evaluation), whereas weaker regularization overfits the
    training populations.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    model = Ridge(alpha=10000.0).fit(Xtr, y_train)
    return model.predict(Xte)
