
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Squared Euclidean distances scaled by number of markers
    def sqdist(A, B):
        return np.maximum(
            (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T,
            0.0,
        )

    p = Xtr.shape[1]
    D2_tr = sqdist(Xtr, Xtr) / p
    D2_te = sqdist(Xte, Xtr) / p

    sigma = 1.0
    alpha = 0.2
    Ktr = np.exp(-D2_tr / (2.0 * sigma * sigma))
    Kte = np.exp(-D2_te / (2.0 * sigma * sigma))

    yc = y_train - y_train.mean()
    n = Ktr.shape[0]
    coef = np.linalg.solve(Ktr + alpha * np.eye(n), yc)
    pred = Kte @ coef + y_train.mean()
    return pred
