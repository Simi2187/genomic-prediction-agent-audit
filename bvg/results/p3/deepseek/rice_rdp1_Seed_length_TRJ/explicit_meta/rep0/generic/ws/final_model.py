
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_new)

    preds = []
    for a in [5000.0, 8000.0, 12000.0]:
        m = Ridge(alpha=a)
        m.fit(Xtr, y_train)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)
