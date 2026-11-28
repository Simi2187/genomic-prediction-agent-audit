import numpy as np
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
def fit_predict(X_train, y_train, X_new):
    model.fit(X_train, y_train)
    return model.predict(X_new)
def predict(X_new):
    return model.predict(X_new)