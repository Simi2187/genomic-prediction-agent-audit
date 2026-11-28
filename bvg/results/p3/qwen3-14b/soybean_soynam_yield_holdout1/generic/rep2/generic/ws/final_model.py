import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

def fit_predict(X_train, y_train, X_new):
    model = GradientBoostingRegressor(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)