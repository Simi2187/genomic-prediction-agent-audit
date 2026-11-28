
import numpy as np
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    if X_new.ndim == 1:
        X_new = X_new.reshape(1, -1)

    # Center markers using training means
    mu = X_train.mean(axis=0)
    Xtr_c = X_train - mu
    Xte_c = X_new - mu

    p = Xtr_c.shape[1]
    # Genomic relationship matrix (linear kernel)
    G = (Xtr_c @ Xtr_c.T) / p
    ym = y_train.mean()
    yc = y_train - ym

    # Eigendecomposition for fast ridge (GBLUP) across alpha grid
    w, V = np.linalg.eigh(G)
    w = np.clip(w, 0.0, None)
    Vty = V.T @ yc

    alphas = np.concatenate([[0.01, 0.03, 0.1, 0.3], np.logspace(0, 3, 20)])
    best = None
    for lam in alphas:
        a = V @ (Vty / (w + lam))
        # training-set fit correlation (no intercept needed on centered G)
        pred_tr = G @ a + ym
        r = pearsonr(pred_tr, y_train)[0]
        if best is None or r > best[0]:
            best = (r, lam, a)

    _, lam, a = best
    Gte = (Xte_c @ Xtr_c.T) / p
    return Gte @ a + ym
