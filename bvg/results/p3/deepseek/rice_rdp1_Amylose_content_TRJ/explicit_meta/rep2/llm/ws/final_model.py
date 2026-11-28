import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float); y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    mu = X_train.mean(0); sd = X_train.std(0); sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd; Xte = (X_new - mu) / sd
    alphas = [100.0, 300.0, 1000.0, 3000.0, 10000.0]
    best_a, best_s = 1000.0, -2.0
    kf = KFold(n_splits=min(5, Xtr.shape[0]), shuffle=True, random_state=0)
    for a in alphas:
        ss = []
        for tr, te in kf.split(Xtr):
            m = Ridge(alpha=a).fit(Xtr[tr], y_train[tr]); p = m.predict(Xtr[te])
            if np.std(p) > 0: ss.append(np.corrcoef(p, y_train[te])[0, 1])
        if ss and np.mean(ss) > best_s: best_s, best_a = np.mean(ss), a
    return Ridge(alpha=best_a).fit(Xtr, y_train).predict(Xte)
