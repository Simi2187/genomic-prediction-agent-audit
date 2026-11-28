import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via kernel ridge regression (GBLUP).

    X_train: (n, p) marker dosage matrix (0/1/2, imputed)
    y_train: (n,) phenotypes
    X_new:   (m, p) marker dosages for new individuals
    Returns (m,) predicted phenotypes.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    # Linear (VanRaden) genomic relationship kernel
    K = Xtr @ Xtr.T / p
    yc = y_train - y_train.mean()
    n = Xtr.shape[0]

    # Select ridge penalty by leave-one-out style GCV over a grid.
    lam_grid = np.logspace(-3, 5, 33)
    best_lam, best_gcv = None, np.inf
    for lam in lam_grid:
        A = K + lam * np.eye(n)
        try:
            Ainv_y = np.linalg.solve(A, yc)
        except np.linalg.LinAlgError:
            continue
        # GCV: residual sum of squares / (1 - trace(H)/n)^2 with H = K A^{-1}
        Ainv = np.linalg.inv(A)
        H_diag = np.einsum("ij,ji->i", K, Ainv)
        resid = yc - K @ Ainv_y
        rss = float(resid @ resid)
        denom = (1.0 - H_diag.mean()) ** 2
        gcv = rss / (n * denom) if denom > 0 else np.inf
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lam

    lam = best_lam if best_lam is not None else 1.0
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)
    K_new = Xte @ Xtr.T / p
    return K_new @ alpha + y_train.mean()
