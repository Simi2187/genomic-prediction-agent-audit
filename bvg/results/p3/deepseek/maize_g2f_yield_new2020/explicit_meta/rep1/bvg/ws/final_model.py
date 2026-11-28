import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction model.

    X_train: (n_train, n_markers) genotypes coded 0/1/2
    y_train: (n_train,) phenotypes
    X_new:   (n_new, n_markers) genotypes to predict
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Standardize markers using TRAINING statistics only (no leakage)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p
    n = G.shape[0]

    # GBLUP ridge regularization (small alpha for cross-year generalization)
    alpha = 0.05
    A = G + alpha * np.eye(n)
    try:
        a = np.linalg.solve(A, y_train)
    except np.linalg.LinAlgError:
        a = np.linalg.lstsq(A, y_train, rcond=None)[0]

    Gte = Zte @ Ztr.T / p
    return Gte @ a
