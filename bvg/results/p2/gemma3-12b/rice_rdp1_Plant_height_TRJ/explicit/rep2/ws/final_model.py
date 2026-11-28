
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

alpha = 10.0
l1_ratio = 0.1

scaler = StandardScaler()
model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=500)

def fit_predict(X_train, y_train, X_new):
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
