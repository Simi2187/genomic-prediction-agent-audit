
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_new)

    # Model 1: strongly regularized ridge on all markers (polygenic / GBLUP-like)
    m1 = Ridge(alpha=10000.0).fit(Xtr, y_train)
    p1 = m1.predict(Xte)

    # Model 2: ridge on top-k markers by marginal correlation (train only)
    k = min(200, Xtr.shape[1])
    c = np.empty(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        if col.std() < 1e-12:
            c[j] = 0.0
        else:
            c[j] = np.corrcoef(col, y_train)[0, 1]
    c = np.nan_to_num(c)
    sel = np.argsort(-np.abs(c))[:k]
    m2 = Ridge(alpha=100.0).fit(Xtr[:, sel], y_train)
    p2 = m2.predict(Xte[:, sel])

    # Standardize each prediction set and average (robust to scale differences)
    z1 = (p1 - p1.mean()) / (p1.std() + 1e-9)
    z2 = (p2 - p2.mean()) / (p2.std() + 1e-9)
    z = 0.5 * z1 + 0.5 * z2

    # Rescale back to phenotype units using training mean/std (preserves ranking)
    return z * y_train.std() + y_train.mean()
