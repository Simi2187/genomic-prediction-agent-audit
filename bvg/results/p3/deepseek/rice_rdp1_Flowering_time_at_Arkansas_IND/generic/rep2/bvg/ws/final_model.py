
import numpy as np
from sklearn.linear_model import Ridge

def _center_scale(Xtr, Xte):
    m = Xtr.mean(0)
    s = Xtr.std(0)
    s[s == 0] = 1.0
    return (Xtr - m) / s, (Xte - m) / s

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    Xtr, Xte = _center_scale(X_train, X_new)
    # Moderate-strong ridge regularization chosen to maximize leave-one-
    # subpopulation-out accuracy (cross genetic-group generalization).
    model = Ridge(alpha=2000.0).fit(Xtr, y_train)
    return model.predict(Xte)
