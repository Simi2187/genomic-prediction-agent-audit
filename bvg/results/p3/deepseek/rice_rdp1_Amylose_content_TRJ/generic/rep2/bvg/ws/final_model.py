
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Heavily regularized ridge (generalizes across genetic groups)
    model = Ridge(alpha=50000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
