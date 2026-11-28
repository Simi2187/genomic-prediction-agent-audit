import numpy as np
from sklearn.kernel_ridge import KernelRidge


def fit_predict(X_train, y_train, X_new):
    """Genomic BLUP (GBLUP) for hybrid yield prediction.

    Linear kernel on standardized 0/1/2 marker genotypes, equivalent to ridge
    regression on all markers (GBLUP). A fresh model is trained on the supplied
    training data at every call.

    Parameters
    ----------
    X_train : (n_train, n_markers) array of genotypes coded 0/1/2
    y_train : (n_train,) array of relative hybrid yield effects
    X_new   : (n_new, n_markers) array of genotypes to predict

    Returns
    -------
    predictions : (n_new,) numpy array
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0.0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    m = Ztr.shape[1]
    K_tr = (Ztr @ Ztr.T) / m
    K_te = (Zte @ Ztr.T) / m

    # alpha tuned by repeated random 5-fold cross-validation
    model = KernelRidge(kernel="precomputed", alpha=50.0)
    model.fit(K_tr, y_train)
    return model.predict(K_te)
