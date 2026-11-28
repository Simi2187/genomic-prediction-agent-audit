import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler(with_mean=False)
def fit_predict(X_train, y_train, X_new):
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = Ridge(alpha=0.05, solver="lsqr")
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)