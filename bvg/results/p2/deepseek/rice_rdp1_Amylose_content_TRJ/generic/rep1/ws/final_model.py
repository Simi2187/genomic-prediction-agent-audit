
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)

    # Remove monomorphic markers based on training data
    keep = X_train.var(axis=0) > 0
    Xtr = X_train[:, keep]
    Xn = X_new[:, keep]

    # Ridge regression on standardized markers (best CV alpha ~1000-1500)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xn_s = scaler.transform(Xn)

    model = Ridge(alpha=1200.0)
    model.fit(Xtr_s, y_train)
    return model.predict(Xn_s)
