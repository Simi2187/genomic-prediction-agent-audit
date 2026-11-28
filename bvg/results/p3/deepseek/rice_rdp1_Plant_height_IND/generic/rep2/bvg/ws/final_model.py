import numpy as np
from sklearn.linear_model import Ridge

ALPHA = 50000

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    model = Ridge(alpha=ALPHA)
    model.fit((X_train - mu) / sd, y_train)
    return model.predict((X_new - mu) / sd)
