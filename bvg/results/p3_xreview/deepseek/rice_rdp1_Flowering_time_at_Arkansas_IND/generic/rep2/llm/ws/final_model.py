
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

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

    alphas = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
    # tune alpha by internal 5-fold CV on the training data
    inner = KFold(n_splits=5, shuffle=True, random_state=0)
    best_alpha = alphas[0]
    best_score = -np.inf
    for a in alphas:
        preds = np.zeros(len(y_train))
        for itr, ite in inner.split(Xtr):
            m = Ridge(alpha=a).fit(Xtr[itr], y_train[itr])
            preds[ite] = m.predict(Xtr[ite])
        sc = pearsonr(preds, y_train)[0]
        if sc > best_score:
            best_score = sc
            best_alpha = a

    model = Ridge(alpha=best_alpha).fit(Xtr, y_train)
    return model.predict(Xte)
