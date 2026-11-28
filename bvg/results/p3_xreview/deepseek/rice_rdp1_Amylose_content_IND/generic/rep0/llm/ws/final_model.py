
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    model = Ridge(alpha=100.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
