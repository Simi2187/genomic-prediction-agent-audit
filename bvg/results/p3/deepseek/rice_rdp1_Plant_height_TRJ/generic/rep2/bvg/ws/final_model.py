
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction robust to cross-population transfer.
    Selects the top markers by association with the trait (computed on the
    training data only), then fits a heavily regularized ridge regression."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    Xc = X_train - X_train.mean(axis=0)
    yc = y_train - y_train.mean()
    num = Xc.T @ yc
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum() + 1e-12)
    corr = num / den
    k = min(200, X_train.shape[1])
    idx = np.argsort(-np.abs(corr))[:k]

    Xtr = X_train[:, idx]
    mu = Xtr.mean(axis=0)
    model = Ridge(alpha=100000.0)
    model.fit(Xtr - mu, y_train)
    return model.predict(X_new[:, idx] - mu)
