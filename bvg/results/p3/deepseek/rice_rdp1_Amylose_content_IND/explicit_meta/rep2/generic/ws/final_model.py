import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_new)
    preds = []
    for alpha in (500.0, 1000.0, 2000.0):
        m = Ridge(alpha=alpha)
        m.fit(Xtr, y_train)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)
