
import numpy as np
from sklearn.linear_model import Ridge

def _std(X_train, X_new):
    p = X_train.mean(0)
    keep = (p > 0.01) & (p < 0.99)
    pk = p[keep]
    denom = np.sqrt(2 * pk * (1 - pk))
    Xtr = (X_train[:, keep] - 2 * pk) / denom
    Xn = (X_new[:, keep] - 2 * pk) / denom
    return Xtr, Xn

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    Xtr, Xn = _std(X_train, X_new)
    model = Ridge(alpha=3000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xn)
