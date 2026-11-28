import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)
    model = Ridge(alpha=1.0, max_iter=10000)
    model.fit(X_train_std, y_train)
    return model.predict(X_new_std)
