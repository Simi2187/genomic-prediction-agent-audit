
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers (fit on training data only)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_new)

    # Ridge regression with strong regularization for cross-population robustness.
    # Alpha chosen via leave-one-subpopulation-out cross-validation.
    model = Ridge(alpha=5000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
