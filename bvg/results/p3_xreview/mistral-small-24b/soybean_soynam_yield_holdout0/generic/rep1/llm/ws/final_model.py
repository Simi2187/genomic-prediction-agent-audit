
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    bayesian_ridge = BayesianRidge()
    bayesian_ridge.fit(X_train_scaled, y_train)
    return bayesian_ridge.predict(X_new_scaled)
