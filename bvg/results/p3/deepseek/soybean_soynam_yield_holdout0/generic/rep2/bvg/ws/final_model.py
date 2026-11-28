
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for grain yield in soybean (SoyNAM).

    Intended use: predicting lines from NEW biparental families (new crosses)
    not present in the training data. In this regime family identity carries
    no information that can be transferred, so a regularized marker-based
    (ridge) regression on centered SNP dosages is used.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers (dosages 0/1/2) using training means.
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Ridge regression on markers. alpha chosen by leave-family-out CV.
    model = Ridge(alpha=200.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
