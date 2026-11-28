
import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    """GBLUP / genomic prediction for maize yield.

    X_train, X_new: (n, m) genotype arrays coded 0/1/2.
    y_train: (n,) phenotype.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    m = Ztr.shape[1]
    # Genomic relationship matrices (linear kernel)
    Ktr = Ztr @ Ztr.T / m
    Kte = Zte @ Ztr.T / m

    yc = y - y.mean()
    lam = 0.7  # ridge / shrinkage parameter (tuned by cross-validation)
    n = Ktr.shape[0]
    alpha = solve(Ktr + lam * np.eye(n), yc)
    pred = Kte @ alpha
    return pred + y.mean()
