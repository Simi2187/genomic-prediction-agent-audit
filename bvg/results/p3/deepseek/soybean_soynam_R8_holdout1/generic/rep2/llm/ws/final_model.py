
import numpy as np
from sklearn.kernel_ridge import KernelRidge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction (GBLUP via kernel ridge on the genomic relationship matrix).

    X_train, X_new: numpy arrays of genotypes coded 0/1/2, shape (n, m).
    y_train: numpy array of phenotypes, shape (n,).
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means (no scaling needed for GBLUP G-matrix,
    # but standardizing is harmless and keeps the G diagonal ~1).
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    m = X_train.shape[1]
    G_tr = (Ztr @ Ztr.T) / m
    G_te = (Zte @ Ztr.T) / m

    # Center y for stable intercept handling
    y_mean = y_train.mean()
    yc = y_train - y_mean

    model = KernelRidge(alpha=0.2, kernel="precomputed")
    model.fit(G_tr, yc)
    return model.predict(G_te) + y_mean
