
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on SNP markers.

    Trained fresh on each call. Ridge (L2) penalty is well suited to the
    p >> n SNP setting and gave the best leave-family-out accuracy in
    cross-validation on the SoyNAM data.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    model = Ridge(alpha=300.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
