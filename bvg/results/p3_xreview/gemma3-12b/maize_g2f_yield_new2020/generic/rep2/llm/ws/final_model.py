
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    ridge = Ridge(alpha=1000.0)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)

