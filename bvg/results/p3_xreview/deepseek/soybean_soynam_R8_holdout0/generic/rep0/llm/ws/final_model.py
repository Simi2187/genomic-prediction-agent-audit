import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Ensemble GBLUP + ridge genomic prediction.

    Hyperparameters (lambda=0.2, alpha=500, equal weights) were tuned by
    leave-family-out cross-validation, matching the intended use of
    predicting lines from new biparental families not present in training.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = y_train.mean()
    yc = y_train - mu
    n = X_train.shape[0]

    freq = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * freq
    Znew = X_new - 2.0 * freq
    denom = 2.0 * np.sum(freq * (1.0 - freq))
    if denom <= 0:
        denom = 1.0

    # GBLUP component
    G_train = (Ztr @ Ztr.T) / denom
    G_cross = (Znew @ Ztr.T) / denom
    lam = 0.2
    alpha = np.linalg.solve(G_train + lam * np.eye(n), yc)
    pred_gblup = G_cross @ alpha + mu

    # Ridge component on standardized markers (dual form)
    Xm = X_train.mean(axis=0)
    Xs = X_train.std(axis=0)
    Xs[Xs < 1e-8] = 1e-8
    Xtr_s = (X_train - Xm) / Xs
    Xnew_s = (X_new - Xm) / Xs
    a = 500.0
    K = Xtr_s @ Xtr_s.T
    dual = np.linalg.solve(K + a * np.eye(n), yc)
    pred_ridge = (Xnew_s @ Xtr_s.T) @ dual + mu

    return 0.5 * pred_gblup + 0.5 * pred_ridge
