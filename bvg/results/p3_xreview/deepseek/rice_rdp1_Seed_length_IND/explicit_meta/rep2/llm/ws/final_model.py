import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Seed length for unseen rice accessions.

    SNP markers (columns) are standardized using TRAINING statistics only,
    then a Ridge regression (alpha=3000) is fit on all markers and used to
    predict X_new. This design transfers across genetic groups better than
    relationship-matrix (G-BLUP) models, which encode population structure.

    Parameters
    ----------
    X_train : (n_train, n_markers) array, SNP genotypes coded 0/1/2
    y_train : (n_train,) array of phenotype values
    X_new   : (n_new, n_markers) array, SNP genotypes coded 0/1/2

    Returns
    -------
    predictions : (n_new,) numpy array
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xn = scaler.transform(X_new)

    model = Ridge(alpha=3000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xn)
