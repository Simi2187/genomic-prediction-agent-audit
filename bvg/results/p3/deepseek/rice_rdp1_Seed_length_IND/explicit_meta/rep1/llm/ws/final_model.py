
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # MAF filter based on training data
    af = X_train.mean(axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep = maf > 0.05
    if keep.sum() < 100:
        keep = maf > 0.0
    if keep.sum() < 10:
        keep = np.ones(X_train.shape[1], dtype=bool)

    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    # Standardize markers using training statistics
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-9] = 1e-9
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd

    model = Ridge(alpha=5000.0)
    model.fit(Ztr, y_train)
    return model.predict(Zte)
