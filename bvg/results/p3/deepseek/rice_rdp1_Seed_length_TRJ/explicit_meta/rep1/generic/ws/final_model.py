
import numpy as np
from sklearn.linear_model import Ridge

_ALPHAS = [10000.0, 20000.0, 30000.0, 50000.0]

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd
    ymu = y_train.mean()
    preds = []
    for a in _ALPHAS:
        m = Ridge(alpha=a)
        m.fit(Xtr, y_train - ymu)
        preds.append(m.predict(Xte))
    return np.ravel(np.mean(preds, axis=0)) + ymu
