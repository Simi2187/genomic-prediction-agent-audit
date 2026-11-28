import numpy as np
from sklearn.ensemble import RandomForestRegressor
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    return model.predict(X_new)
