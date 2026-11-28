import numpy as np
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
def filter_subpopulation(X, y, subpopulation):
    return X[df['subpopulation'] != subpopulation], y[df['subpopulation'] != subpopulation]
