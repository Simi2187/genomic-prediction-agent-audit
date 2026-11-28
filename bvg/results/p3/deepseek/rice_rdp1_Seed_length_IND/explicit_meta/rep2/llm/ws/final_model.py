import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Seed length for transfer to an unrepresented
    genetic group.

    Strategy: standardize SNP markers using training statistics, center the
    phenotype on the training mean, and fit a strongly-regularized Ridge
    regression (alpha=12000) on all markers. Heavy shrinkage reduces
    overfitting to the population structure of the training set, which
    improves transferability to genetically distant groups.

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

    mu = y_train.mean()
    model = Ridge(alpha=12000.0)
    model.fit(Xtr, y_train - mu)
    return mu + model.predict(Xn)
