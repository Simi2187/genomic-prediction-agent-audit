
import numpy as np


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    Ztr = X_train - mu
    Zte = X_new - mu

    # Genomic relationship matrix (VanRaden-style, scaled by number of markers)
    G = Ztr @ Ztr.T / Ztr.shape[1]
    n = G.shape[0]

    # Tune shrinkage lambda using training-data fit as proxy
    best_lam, best_score = 1.0, -np.inf
    for lam in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
        K = G + lam * np.eye(n)
        try:
            alpha = np.linalg.solve(K, y_train - y_train.mean())
        except np.linalg.LinAlgError:
            continue
        pred = y_train.mean() + G @ alpha
        score = np.corrcoef(pred, y_train)[0, 1]
        if score > best_score:
            best_score, best_lam = score, lam

    lam = best_lam
    K = G + lam * np.eye(n)
    alpha = np.linalg.solve(K, y_train - y_train.mean())
    Gte = Zte @ Ztr.T / Ztr.shape[1]
    return y_train.mean() + Gte @ alpha
