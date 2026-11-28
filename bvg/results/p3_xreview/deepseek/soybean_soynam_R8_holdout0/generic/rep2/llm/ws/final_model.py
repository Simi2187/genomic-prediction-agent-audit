
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import KFold


def _gblup_fit(Xtr, ytr, lam):
    """Fit GBLUP with fixed penalty; return (mu, Xtr_c, V, eigenvalues, alpha_coef, ym)."""
    mu = Xtr.mean(axis=0)
    A = Xtr - mu
    p = A.shape[1]
    G = (A @ A.T) / p
    ym = ytr.mean()
    yc = ytr - ym
    w, V = np.linalg.eigh(G)
    w = np.clip(w, 0.0, None)
    a = V @ ((V.T @ yc) / (w + lam))
    return mu, A, ym, a


def _gblup_predict(Xte, mu, A, ym, a):
    B = Xte - mu
    p = A.shape[1]
    Gte = (B @ A.T) / p
    return Gte @ a + ym


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    if X_new.ndim == 1:
        X_new = X_new.reshape(1, -1)

    # Candidate ridge penalties (small values matter for genomic prediction).
    alphas = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])

    # Select lambda by K-fold cross-validation on the TRAINING data only.
    # (Using training-set fit correlation would favor near-interpolation and is invalid.)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    scores = {lam: [] for lam in alphas}
    for tr, va in kf.split(X_train):
        mu = X_train[tr].mean(axis=0)
        A = X_train[tr] - mu
        B = X_train[va] - mu
        p = A.shape[1]
        G = (A @ A.T) / p
        ym = y_train[tr].mean()
        yc = y_train[tr] - ym
        w, V = np.linalg.eigh(G)
        w = np.clip(w, 0.0, None)
        Vty = V.T @ yc
        Gv = (B @ A.T) / p
        for lam in alphas:
            a = V @ (Vty / (w + lam))
            pred = Gv @ a + ym
            # guard against constant predictions
            if np.std(pred) > 0:
                scores[lam].append(pearsonr(pred, y_train[va])[0])
            else:
                scores[lam].append(-1.0)

    best_lam = max(alphas, key=lambda lam: np.mean(scores[lam]))

    # Refit on all training data with the selected penalty.
    mu, A, ym, a = _gblup_fit(X_train, y_train, best_lam)
    return _gblup_predict(X_new, mu, A, ym, a)
