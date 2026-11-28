import numpy as np
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_new, y_new):
    model = RandomForestRegressor(n_estimators=100, n_jobs=-1)
    model.fit(X_new, y_new)
    return model.predict(X_new)
