import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = ElasticNet()
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
