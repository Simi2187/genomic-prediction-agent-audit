import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    mu = X_train.mean(axis=0)
    Xc = X_train - mu
    Xn = X_new - mu
    gmean = y_train.mean()
    yc = y_train - gmean
    model = Ridge(alpha=300.0)
    model.fit(Xc, yc)
    return model.predict(Xn) + gmean
