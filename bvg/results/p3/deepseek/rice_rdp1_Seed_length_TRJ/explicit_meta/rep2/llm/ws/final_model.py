import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of a quantitative trait from SNP markers.

    Ridge regression on standardized markers. Marker means and standard
    deviations are computed from the training set and applied to the new set.
    A new model is trained on every call (no files are loaded).

    Parameters
    ----------
    X_train : (n_train, n_markers) array, genotypes coded 0/1/2
    y_train : (n_train,) array of phenotype values
    X_new   : (n_new, n_markers) array, genotypes coded 0/1/2

    Returns
    -------
    (n_new,) array of predicted phenotype values
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0.0] = 1.0

    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    model = Ridge(alpha=3000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
