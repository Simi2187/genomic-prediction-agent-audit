
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    ridge = Ridge(alpha=0.1)
    ridge.fit(X_train_scaled, y_train)
    predictions = ridge.predict(X_new_scaled)
    return predictions
