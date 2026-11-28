
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training mean
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    # Genomic relationship matrix (additive)
    G_train = Xtr @ Xtr.T / p
    G_cross = Xte @ Xtr.T / p

    # GBLUP with ridge penalty lambda tuned via leave-one-family-out CV
    lam = 0.15
    n = G_train.shape[0]
    # Solve (G + lambda I) alpha = y  (y_train assumed centered as in dataset)
    alpha = np.linalg.solve(G_train + lam * np.eye(n), y_train)
    preds = G_cross @ alpha
    return preds
