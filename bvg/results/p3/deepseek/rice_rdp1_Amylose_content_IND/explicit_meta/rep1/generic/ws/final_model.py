
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of rice grain amylose content (%)

    Model: strongly regularized ridge regression on standardized 0/1/2 marker
    genotypes (equivalent to GBLUP). Standardization is fit on the training data
    only. Regularization was selected to be robust across genetic groups.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_new)

    model = Ridge(alpha=10000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
