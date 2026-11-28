
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    lasso = Lasso(alpha=str(alpha), max_iter=5000)
    lasso.fit(X_train_scaled, y_train)

    return lasso.predict(X_new_scaled)
