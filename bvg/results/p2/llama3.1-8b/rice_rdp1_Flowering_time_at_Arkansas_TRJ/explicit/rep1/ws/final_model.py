
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    model = RandomForestRegressor(**grid_search.best_params_)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
