
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = ElasticNet(alpha=0.1, l1_ratio=0.9, random_state=42, max_iter=500).fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
