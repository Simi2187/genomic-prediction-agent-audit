import numpy as np
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_and_predict(X, y, X_new):
    model = train_model(X, y)
    return model.predict(X_new)
