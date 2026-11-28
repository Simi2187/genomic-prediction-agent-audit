
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(random_state=42, n_jobs=-1, max_depth=5, n_estimators=100)
    model.fit(X_train, y_train)
    return model.predict(X_new)
