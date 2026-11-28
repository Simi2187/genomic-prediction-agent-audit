import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    af = X_train.mean(axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep = maf > 0.05
    if keep.sum() == 0:
        keep = np.ones(X_train.shape[1], dtype=bool)
    Xtr = X_train[:, keep]; Xte = X_new[:, keep]
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0); sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    Ztr = Xtr - Xtr.mean(axis=0); Zte = Xte - Xtr.mean(axis=0)
    p = Ztr.shape[1]
    Ktr = Ztr @ Ztr.T / p
    Kte = Zte @ Ztr.T / p
    ybar = y_train.mean()
    lam = 1.0
    alpha = np.linalg.solve(Ktr + lam * np.eye(len(y_train)), y_train - ybar)
    return Kte @ alpha + ybar
