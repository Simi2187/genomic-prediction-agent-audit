
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=10, max_depth=5, min_samples_split=5, min_samples_leaf=5, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)

