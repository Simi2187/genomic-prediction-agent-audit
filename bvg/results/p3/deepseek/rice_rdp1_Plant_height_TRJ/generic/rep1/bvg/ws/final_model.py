
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Genomic prediction robust to population structure (cross-subpopulation use).
    Ensemble of k-nearest-neighbour regressors in genotype space. Local genotype
    similarity transfers additive signal better than global marker-effect models
    (e.g. rrBLUP/GBLUP) when the test individuals come from a subpopulation not
    represented in the training set.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    ks = (15, 20, 25, 30, 40, 50)
    preds = []
    for k in ks:
        kk = min(k, len(y_train))
        m = KNeighborsRegressor(n_neighbors=kk)
        m.fit(X_train, y_train)
        preds.append(m.predict(X_new))
    return np.mean(preds, axis=0)
