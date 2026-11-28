import numpy as np
from sklearn.ensemble import RandomForestRegressor
class Model:
    def fit_predict(self, X, y):
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        return model.predict(X)
model = Model()
def fit_predict(X_train, y_train, X_new):
    return model.fit_predict(X_train, y_train)
