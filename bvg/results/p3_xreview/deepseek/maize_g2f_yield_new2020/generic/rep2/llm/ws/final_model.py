import numpy as np

def _gpred(Xtr, ytr, Xte, lam):
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0) + 1e-9
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    Gtr = (A @ A.T) / A.shape[1]; Gte = (B @ A.T) / A.shape[1]
    return Gte @ np.linalg.solve(Gtr + lam * np.eye(len(ytr)), ytr)

def fit_predict(X_train, y_train, X_new):
    """GBLUP (RR-BLUP equivalent). Ridge penalty is selected by inner 5-fold CV
    on the training data only; marker standardization also uses training stats only."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Inner CV to pick lambda (no leakage from X_new / y_new)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y_train))
    folds = np.array_split(idx, 5)
    best_r, best_lam = -2.0, 0.3
    for lam in (0.1, 0.3, 1.0, 3.0):
        preds = np.zeros(len(y_train))
        for f in folds:
            te = f; tr = np.setdiff1d(idx, f, assume_unique=False)
            preds[te] = _gpred(X_train[tr], y_train[tr], X_train[te], lam)
        r = np.corrcoef(preds, y_train)[0, 1]
        if r > best_r:
            best_r, best_lam = r, lam

    return _gpred(X_train, y_train, X_new, best_lam)
