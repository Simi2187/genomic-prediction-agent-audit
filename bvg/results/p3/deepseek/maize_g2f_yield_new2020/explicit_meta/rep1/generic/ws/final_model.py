
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # GBLUP via genomic relationship matrix
    p = Xtr.shape[1]
    G = Xtr @ Xtr.T / p
    n = G.shape[0]
    alpha = 0.3
    A = G + alpha * np.eye(n)
    try:
        a = np.linalg.solve(A, y_train)
    except np.linalg.LinAlgError:
        a = np.linalg.lstsq(A, y_train, rcond=None)[0]

    Gte = Xte @ Xtr.T / p
    preds = Gte @ a

    # Center predictions to training mean
    preds = preds - preds.mean() + y_train.mean()
    return preds
