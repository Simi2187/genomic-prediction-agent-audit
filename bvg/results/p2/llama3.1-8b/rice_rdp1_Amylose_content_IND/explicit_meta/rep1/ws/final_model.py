import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if X_new.size > 0:
        X_new_scaled = scaler.transform(X_new)
    else:
        X_new_scaled = np.array([])
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
