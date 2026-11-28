import numpy as np
import pickle
def fit_predict(X_train, y_train, X_new):
    model = RandomForestRegressor(n_estimators=100)
    model.fit(X_train, y_train)
    return model.predict(X_new)
