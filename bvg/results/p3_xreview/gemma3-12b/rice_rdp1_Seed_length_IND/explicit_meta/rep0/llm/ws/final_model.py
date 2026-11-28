
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train = scaler.transform(X_train)
    X_new = scaler.transform(X_new)
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    return model.predict(X_new)
