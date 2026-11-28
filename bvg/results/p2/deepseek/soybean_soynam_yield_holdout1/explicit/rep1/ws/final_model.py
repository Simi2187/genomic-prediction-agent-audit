
import numpy as np

def _gblup_fit_predict(Xtr, ytr, Xte, alpha):
    m = Xtr.mean(axis=0)
    Xtr_c = Xtr - m
    Xte_c = Xte - m
    Ktr = Xtr_c @ Xtr_c.T
    n = Ktr.shape[0]
    A = Ktr + alpha * np.eye(n)
    yc = ytr - ytr.mean()
    coef = np.linalg.solve(A, yc)
    Kte = Xte_c @ Xtr_c.T
    return ytr.mean() + Kte @ coef

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    m = X_train.mean(axis=0)
    Xc = X_train - m
    scale = float((Xc * Xc).sum() / X_train.shape[0])
    if scale <= 0:
        scale = 1.0

    cands = np.array([0.05, 0.1, 0.2, 0.4, 0.8]) * scale

    rng = np.random.RandomState(0)
    n = X_train.shape[0]
    idx = rng.permutation(n)
    k = 5
    fold_sizes = np.full(k, n // k)
    fold_sizes[: n % k] += 1
    folds = []
    start = 0
    for fs in fold_sizes:
        folds.append(idx[start:start + fs])
        start += fs

    best_alpha = float(cands[len(cands) // 2])
    best_r = -2.0
    for alpha in cands:
        preds = np.zeros(n)
        for f in folds:
            te = f
            tr = np.setdiff1d(np.arange(n), te, assume_unique=False)
            preds[te] = _gblup_fit_predict(X_train[tr], y_train[tr], X_train[te], alpha)
        if preds.std() > 0:
            r = np.corrcoef(preds, y_train)[0, 1]
        else:
            r = -2.0
        if r > best_r:
            best_r = r
            best_alpha = float(alpha)

    return _gblup_fit_predict(X_train, y_train, X_new, best_alpha)
