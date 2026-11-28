
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

def fit_predict(X_train, y_train, X_new):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    for train_idx, _ in skf.split(X_train, y_train):
        model.fit(X_train[train_idx], y_train[train_idx])
    return model.predict(X_new)
