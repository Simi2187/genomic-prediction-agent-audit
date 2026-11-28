
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on standardized SNP markers.

    Trains a new model on (X_train, y_train) each call and predicts X_new.
    Markers are coded 0/1/2; a MAF filter and standardization use training-set
    statistics only.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    af = X_train.mean(0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep = maf > 0.05
    if keep.sum() == 0:
        keep = np.ones(X_train.shape[1], dtype=bool)

    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    model = Ridge(alpha=500.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
