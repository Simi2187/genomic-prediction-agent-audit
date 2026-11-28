
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=3000))
    model.fit(X_train, y_train)
    return model.predict(X_new)
