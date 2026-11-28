import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Marker filtering by minor allele frequency
    af = X_train.mean(axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep = maf > 0.05
    if keep.sum() < 50:
        keep = np.ones(X_train.shape[1], dtype=bool)

    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    # Standardize markers
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    # Ridge with alpha chosen by internal 5-fold CV over a grid
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y_train))
    grid = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0]
    best_a, best_mse = 500.0, np.inf
    for a in grid:
        errs = []
        for k in range(5):
            tei = idx[k::5]
            tri = np.setdiff1d(idx, tei)
            if len(tri) < 10 or len(tei) < 1:
                continue
            m = Ridge(alpha=a).fit(Xtr[tri], y_train[tri])
            errs.append(np.mean((m.predict(Xtr[tei]) - y_train[tei]) ** 2))
        if errs:
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_mse = mse
                best_a = a

    model = Ridge(alpha=best_a).fit(Xtr, y_train)
    return model.predict(Xte)
