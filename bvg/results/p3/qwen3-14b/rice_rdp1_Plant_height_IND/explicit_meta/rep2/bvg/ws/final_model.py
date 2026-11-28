import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    rf = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    return rf.predict(X_new)