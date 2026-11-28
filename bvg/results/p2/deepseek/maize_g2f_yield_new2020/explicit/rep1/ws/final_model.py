import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Ztr = (X_train - mu) / sd
    Znew = (X_new - mu) / sd

    # VanRaden genomic relationship matrix
    m = Ztr.shape[1]
    K = Ztr @ Ztr.T / m
    Kn = Znew @ Ztr.T / m

    lam = 0.3
    ymean = y_train.mean()
    A = K + lam * np.eye(K.shape[0])
    alpha = np.linalg.solve(A, y_train - ymean)
    return Kn @ alpha + ymean
