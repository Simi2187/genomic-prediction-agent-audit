
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = Ridge(alpha=100.0, solver='sag', max_iter=1000)
    model.fit(X_train_scaled, y_train)
    X_new_scaled = scaler.transform(X_new)
    return model.predict(X_new_scaled)
