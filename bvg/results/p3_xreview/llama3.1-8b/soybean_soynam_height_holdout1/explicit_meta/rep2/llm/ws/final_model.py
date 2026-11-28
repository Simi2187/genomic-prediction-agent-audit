import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = RidgeCV(alphas=[1, 10, 100], cv=10)
    model.fit(X_scaled, y_train)
    return model.predict(X_new_scaled)
