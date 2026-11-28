
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _krr(Xtr, ytr, Xte):
    p = Xtr.shape[1]
    gamma = 1.0 / p
    lam = 0.1
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    K = rbf_kernel(Ztr, gamma=gamma)
    Kte = rbf_kernel(Zte, Ztr, gamma=gamma)
    yc = ytr - ytr.mean()
    alpha = np.linalg.solve(K + lam * np.eye(len(ytr)), yc)
    return Kte @ alpha + ytr.mean()


def _ridge(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    r = Ridge(alpha=1000.0).fit(sc.transform(Xtr), ytr)
    return r.predict(sc.transform(Xte))


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    w = 0.8
    return w * _krr(X_train, y_train, X_new) + (1.0 - w) * _ridge(X_train, y_train, X_new)
