
import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Parameters
    ----------
    X_train : (n, p) array, genotypes coded 0/1/2
    y_train : (n,) array, phenotypes
    X_new   : (m, p) array, genotypes of individuals to predict

    Returns
    -------
    (m,) array of predicted phenotypes.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0.0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]

    # VanRaden genomic relationship matrix
    K = Ztr @ Ztr.T / p

    ymean = y_train.mean()
    yc = y_train - ymean

    # Ridge / GBLUP shrinkage (ratio of residual to genetic variance)
    lam = 1.0
    n = K.shape[0]
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    Kte = Zte @ Ztr.T / p
    return ymean + Kte @ alpha
