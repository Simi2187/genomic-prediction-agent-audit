
import numpy as np


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    if X_new.ndim == 1:
        X_new = X_new.reshape(1, -1)

    alphas = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])

    mu = X_train.mean(axis=0)
    Xc = X_train - mu
    p = Xc.shape[1]
    G = (Xc @ Xc.T) / p
    ym = y_train.mean()
    yc = y_train - ym
    w, V = np.linalg.eigh(G)
    w = np.clip(w, 0.0, None)
    Vty = V.T @ yc

    # Select lambda by leave-one-out style generalized CV using the
    # eigendecomposition of the full training GRM. The GCV/LOO error for
    # kernel ridge is: err(lam) = mean( (yc_i - (G a)_i) / (1 - H_ii)^2 )
    # where H = G (G + lam I)^-1. This is cheap once w,V are known.
    VtGV = (V * w).T  # not needed; compute H diag directly
    # H diag: diag(V diag(w/(w+lam)) V^T)
    best_lam = alphas[0]
    best_err = np.inf
    for lam in alphas:
        d = w / (w + lam)              # eigenvalues of H
        H_diag = (V * V) @ d           # diag of V diag(d) V^T
        a = V @ (Vty / (w + lam))
        fit = G @ a
        resid = yc - fit
        denom = (1.0 - H_diag)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        err = np.mean((resid / denom) ** 2)
        if err < best_err:
            best_err = err
            best_lam = lam

    a = V @ (Vty / (w + best_lam))
    Xn = X_new - mu
    Gnew = (Xn @ Xc.T) / p
    return Gnew @ a + ym
