import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on standardized SNP markers.

    Equivalent to GBLUP: ridge on centered/scaled markers with the penalty
    (alpha=600) selected by across-family cross-validation, i.e. the setting
    that matches predicting lines from NEW biparental families (new crosses)
    not present in the training data.

    Parameters
    ----------
    X_train : (n_train, n_markers) array of genotypes coded 0/1/2
    y_train : (n_train,) array of observed trait values
    X_new   : (n_new, n_markers) array of genotypes for new material

    Returns
    -------
    preds : (n_new,) array of predicted trait values
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_new)

    model = Ridge(alpha=600.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
